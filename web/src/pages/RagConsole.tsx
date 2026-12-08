import { FormEvent, ReactNode, useEffect, useMemo, useState } from 'react'
import { Activity, BookOpenText, CheckCircle2, Clock3, Cpu, FileSearch, MessageSquareText, Search, ServerCog, Settings2, Sparkles, TimerReset } from 'lucide-react'
import { api } from '../api'
import { PaidTaskPanel } from '../components/PaidTaskPanel'
import { WorkspaceSelect } from '../components/WorkspaceSelect'
import type { AnswerResult, GraphProvenance, LibraryDocument, RunSummary, SearchResponse, SearchResult, TaskEvent, WebTask, Workspace } from '../types'

const strategies = [
  { id: 'hybrid', label: '综合检索', help: '同时使用本地向量和关键词检索' },
  { id: 'dense', label: '语义检索', help: '查找含义相近的内容' },
  { id: 'bm25', label: '关键词检索', help: '按关键词查找原文；无需在线模型' },
  { id: 'ppr_dual_fill', label: '知识图谱检索', help: '从问题中的实体出发，沿图谱关系扩展并排序来源段落' },
]

const stateLabels: Record<string, string> = {
  running: '进行中', interrupted: '已中断', finished: '已完成', stale: '未正常结束', failed: '失败',
}

function highlightMatch(text: string, query: string): ReactNode {
  const terms = [...new Set(query.trim().split(/\s+/).filter((term) => term.length > 1))]
    .sort((a, b) => b.length - a.length)
  if (!terms.length) return text
  const escaped = terms.map((term) => term.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'))
  const pattern = new RegExp(`(${escaped.join('|')})`, 'giu')
  return text.split(pattern).map((part, index) => terms.some((term) =>
    part.toLocaleLowerCase() === term.toLocaleLowerCase())
    ? <mark key={index}>{part}</mark> : part)
}

export function RagConsole() {
  const [workspaces, setWorkspaces] = useState<Workspace[]>([])
  const [workspace, setWorkspace] = useState('')
  const [strategy, setStrategy] = useState('bm25')
  const [answerStrategy, setAnswerStrategy] = useState('auto')
  const [topK, setTopK] = useState(8)
  const [query, setQuery] = useState('')
  const [response, setResponse] = useState<SearchResponse>()
  const [selected, setSelected] = useState<SearchResult>()
  const [libraryDocs, setLibraryDocs] = useState<LibraryDocument[]>([])
  const [sourceParagraph, setSourceParagraph] = useState<GraphProvenance>()
  const [runs, setRuns] = useState<RunSummary[]>([])
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [task, setTask] = useState<WebTask>()
  const [events, setEvents] = useState<TaskEvent[]>([])
  const [token, setToken] = useState('')
  const [taskBusy, setTaskBusy] = useState(false)

  useEffect(() => {
    api.workspaces().then((items) => {
      setWorkspaces(items)
      const preferred = items.find((item) => item.source === 'user' && item.hasGraph)
        ?? items.find((item) => item.source === 'user')
        ?? items.find((item) => item.id === 'data_musique')
        ?? items[0]
      if (preferred) setWorkspace(preferred.id)
    }).catch((reason: Error) => setError(reason.message))
    const refreshRuns = () => api.runs().then(setRuns).catch(() => undefined)
    void refreshRuns()
    const timer = window.setInterval(refreshRuns, 5000)
    return () => window.clearInterval(timer)
  }, [])

  const current = useMemo(() => workspaces.find((item) => item.id === workspace), [workspace, workspaces])
  const activeRuns = useMemo(() => runs.filter((run) => run.state === 'running'), [runs])
  const sourceGroups = useMemo(() => {
    const groups = new Map<string, LibraryDocument[]>()
    for (const item of libraryDocs) {
      const name = item.source || '来源文件未记录'
      groups.set(name, [...(groups.get(name) ?? []), item])
    }
    return [...groups].map(([name, items]) => ({ name, items }))
  }, [libraryDocs])

  useEffect(() => {
    setResponse(undefined)
    setSelected(undefined)
    setSourceParagraph(undefined)
    setTask(undefined)
    setEvents([])
    setToken('')
    setError('')
  }, [workspace])

  useEffect(() => {
    let cancelled = false
    setLibraryDocs([])
    if (!workspace) return
    void api.documents(workspace).then((result) => {
      if (!cancelled) setLibraryDocs(result.items)
    }).catch(() => {
      if (!cancelled) setLibraryDocs([])
    })
    return () => { cancelled = true }
  }, [workspace])

  useEffect(() => {
    let cancelled = false
    setSourceParagraph(undefined)
    if (!workspace || !selected) return
    void api.graphProvenance(workspace, selected.pid).then((row) => {
      if (!cancelled) setSourceParagraph(row)
    }).catch(() => {
      if (!cancelled) setSourceParagraph(undefined)
    })
    return () => { cancelled = true }
  }, [workspace, selected])

  useEffect(() => {
    if (!task || !['queued', 'running'].includes(task.state)) return
    const timer = window.setInterval(async () => {
      try {
        const [next, nextEvents] = await Promise.all([api.task(task.id), api.taskEvents(task.id)])
        setTask(next); setEvents(nextEvents)
      } catch (reason) { setError(reason instanceof Error ? reason.message : '任务状态读取失败') }
    }, 2000)
    return () => window.clearInterval(timer)
  }, [task])

  useEffect(() => {
    if (current?.hasGraph && strategy !== 'ppr_dual_fill') setStrategy('ppr_dual_fill')
    else if (!current?.hasGraph && strategy.includes('ppr')) setStrategy('bm25')
    else if (!current?.hasDense && strategy === 'dense') setStrategy('bm25')
  }, [current?.hasGraph, current?.hasDense, strategy])

  async function submit(event: FormEvent) {
    event.preventDefault()
    if (!workspace || query.trim().length < 2) return
    setLoading(true)
    setError('')
    try {
      const next = await api.search(workspace, query, strategy, topK)
      setResponse(next)
      setSelected(next.results[0])
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : '查找失败')
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="module-page rag-page">
      <section className="module-heading">
        <div>
          <span className="eyebrow">第二步 · 查找资料</span>
          <h1>智能问答</h1>
          <p>可在原文和知识图谱中检索；生成 IRCoT v3 多跳回答前会明确显示当前模型与费用确认。</p>
        </div>
        <WorkspaceSelect items={workspaces} value={workspace} onChange={setWorkspace} />
      </section>

      <section className="simple-steps query-steps">
        <div className="simple-step active"><b>1</b><span><strong>选择资料库</strong><small>{current?.hasGraph ? '知识图谱已就绪：点击下方按钮即执行 PPR 图检索' : current?.source === 'user' ? '资料已就绪，可进行关键词检索' : '正在使用论文示例测试集'}</small></span></div>
        <div className="simple-step"><b>2</b><span><strong>输入问题</strong><small>系统会在资料中查找最相关的内容</small></span></div>
        <div className="simple-step"><b>3</b><span><strong>核对原文</strong><small>结果保留来源，便于检查是否可靠</small></span></div>
      </section>

      {current && <section className="library-context">
        <div className="library-context-heading">
          <div><span className="section-kicker">本次搜索范围</span><strong>{current.label}</strong><small>{current.source === 'user' ? '用户资料库' : '论文评测示例'} · {sourceGroups.length} 个来源文件 · 展示 {libraryDocs.length} 段原文</small></div>
          <details>
            <summary>展开资料内容</summary>
            <div className="library-source-list">{sourceGroups.map((group) => <article key={group.name}>
              <strong>{group.name}</strong><small>{group.items.length} 段 · 内容预览</small>
              {group.items.slice(0, 4).map((item) => <p key={item.pid}><b>{item.title}</b> · {item.text || '暂无文本预览'}</p>)}
            </article>)}</div>
          </details>
        </div>
        <div className="library-file-list">{sourceGroups.map((group) => <span key={group.name}>{group.name}</span>)}</div>
      </section>}

      {current?.source === 'benchmark' && <div className="notice-banner"><FileSearch size={17} /><span><strong>当前是示例测试集</strong>　它用于算法验证。要查询自己的内容，请先在“知识图谱管理”上传资料。</span></div>}

      <form className="query-console" onSubmit={submit}>
        <div className="query-input-row">
          <Search size={20} />
          <textarea value={query} onChange={(event) => setQuery(event.target.value)} rows={2} aria-label="输入问题" placeholder="输入你想从资料中查找的问题" />
          <button className="primary-action" disabled={loading}>{loading ? <TimerReset className="spin" /> : <Search />}{current?.hasGraph ? '开始图检索' : '开始关键词检索'}</button>
        </div>
        <details className="advanced-options">
          <summary><Settings2 size={15} />高级设置</summary>
          <div className="query-options">
            <label>查找方式
              <select value={strategy} onChange={(event) => setStrategy(event.target.value)}>
                {strategies.map((item) => {
                  const needsGraph = item.id.includes('ppr')
                  const needsDense = item.id === 'dense'
                  const disabled = (needsGraph && !current?.hasGraph) || (needsDense && !current?.hasDense)
                  const suffix = needsGraph && !current?.hasGraph ? '（请先生成图谱）'
                    : needsDense && !current?.hasDense ? '（向量索引未就绪）'
                    : item.id === 'hybrid' && !current?.hasDense ? '（当前使用关键词回退）' : ''
                  return <option key={item.id} value={item.id} disabled={disabled}>{item.label}{suffix}</option>
                })}
              </select>
            </label>
            <span className="strategy-help">{strategy === 'hybrid' && !current?.hasDense ? '当前未配置向量索引，综合检索会稳定降级为关键词检索。' : strategies.find((item) => item.id === strategy)?.help}</span>
            <label className="topk-control">返回资料数量<input type="number" min="1" max="30" value={topK} onChange={(event) => setTopK(Number(event.target.value))} /></label>
            <span className="cost-guard"><CheckCircle2 size={14} />本地查找 · ¥0</span>
          </div>
        </details>
      </form>

      {error && <div className="inline-error">{error}</div>}
      {response?.note && <div className="notice-banner"><FileSearch size={17} /><span>检索阶段：{response.note}。此阶段不调用生成模型；点击右侧“生成 IRCoT v3 答案”后，才会按确认流程调用 Planner 和 Reader。</span></div>}
      {response && <div className="retrieval-caveat">检索排序表示与问题的相关程度，不代表事实正确率。请核对来源文件和原文段落后再判断。</div>}
      {task?.state === 'completed' && task.kind === 'answer' && typeof (task.result as AnswerResult)?.answer === 'string' && <section className="final-answer-panel" aria-live="polite">
        <div className="final-answer-heading"><MessageSquareText size={19} /><span><strong>{(task.result as AnswerResult).answerOrigin === 'reader_cache' ? '缓存中的模型答案' : '本次模型生成的最终答案'}</strong><small>{(task.result as AnswerResult).answerOrigin === 'reader_cache' ? 'Reader 命中已有缓存，本次未再次调用模型' : '已完成 Planner 与 Reader 推理'} · {((task.result as AnswerResult).usage?.planner?.calls ?? 0) + ((task.result as AnswerResult).usage?.reader?.calls ?? 0)} 次模型调用</small></span></div>
        <p>{(task.result as AnswerResult).answer}</p>
        <small>下方“引用证据”列出模型回答时使用的资料来源，可逐条核对原文。</small>
      </section>}

      <section className="rag-workbench">
        <div className="evidence-list">
          <div className="panel-heading">
            <div><FileSearch size={17} /><strong>找到的相关资料</strong></div>
            <span>{response ? `${response.results.length} 条 · ${response.latencyMs} 毫秒` : '等待查找'}</span>
          </div>
          {response?.results.map((item) => (
            <button className={`evidence-row ${selected?.pid === item.pid ? 'active' : ''}`} key={item.pid} onClick={() => setSelected(item)}>
              <b>{String(item.rank).padStart(2, '0')}</b>
              <span><strong>{item.title}</strong><small className="result-source">{item.source || '来源文件未记录'} · 段落 {item.pid}</small>{item.matchedTerms && <small className="retrieval-signals">命中词：{item.matchedTerms.join('、') || '无'} · 关键词排序 {Math.round((item.lexicalScore ?? 0) * 100)}% · 图关联 {Math.round((item.graphScore ?? 0) * 100)}%</small>}<small>{item.text.slice(0, 150)}{item.text.length > 150 ? '…' : ''}</small></span>
            </button>
          ))}
          {!response && <div className="panel-empty"><Search size={28} /><span>输入问题后，点击“开始查找”</span></div>}
          {response && !response.results.length && <div className="panel-empty"><FileSearch size={28} /><span>没有找到相关内容，请换一种问法</span></div>}
        </div>

        <article className="evidence-reader">
          <div className="panel-heading">
            <div><BookOpenText size={17} /><strong>原文内容</strong></div>
            {selected && <span>第 {selected.rank} 条</span>}
          </div>
          {selected ? (
            <div className="reader-body">
              <span className="evidence-rank">相关资料 {selected.rank}</span>
              <h2>{selected.title}</h2>
              <section className="match-excerpt"><strong>检索命中片段</strong><p>{highlightMatch(selected.text, response?.query ?? query)}</p></section>
              <section className="original-excerpt"><strong>来源原文 · {sourceParagraph?.source || selected.source || '文件名未记录'}</strong><p>{sourceParagraph?.sentences.join(' ') || selected.text}</p></section>
              <div className="source-line"><CheckCircle2 size={15} />段落 {selected.pid} · 片段 {selected.chunkId} · 排名 {selected.rank}</div>
            </div>
          ) : (
            <div className="panel-empty"><BookOpenText size={30} /><span>查找后，在左侧选择一条资料查看全文</span></div>
          )}
        </article>

        <aside className="answer-rail">
          <span className="section-kicker">IRCoT v3 回答</span>
          {task?.state === 'completed' ? <div className="generated-answer">
            <MessageSquareText size={22} /><strong>{(task.result as AnswerResult)?.answerOrigin === 'reader_cache' ? '缓存中的模型答案' : '本次模型生成的最终答案'}</strong><p>{(task.result as AnswerResult)?.answer}</p>
          </div> : <div className="locked-reader">
            <Sparkles size={24} />
            <strong>生成多跳答案</strong>
            <p>Planner 逐轮决定下一步搜索内容，TSFB Reader 根据 top-15 证据生成答案。开始前会展示模型与费用确认。</p>
            <label className="answer-retrieval-choice">答案检索方式
              <select value={answerStrategy} onChange={(event) => setAnswerStrategy(event.target.value)}>
                <option value="auto">自动选择（有图时强制 PPR 图检索）</option>
                <option value="ircot">纯文本 IRCoT</option>
                <option value="ircot_graph" disabled={!current?.hasGraph}>图增强 IRCoT{!current?.hasGraph ? '（图谱未就绪）' : ''}</option>
              </select>
            </label>
            <button className="paid-action" disabled={taskBusy || !workspace || query.trim().length < 2} onClick={async () => {
              setTaskBusy(true); setError('')
              try { const next = await api.proposeAnswer(workspace, query.trim(), answerStrategy); setTask(next); setEvents(await api.taskEvents(next.id)); setToken('') }
              catch (reason) { setError(reason instanceof Error ? reason.message : '无法创建回答任务') }
              finally { setTaskBusy(false) }
            }}><Sparkles size={15} />生成 IRCoT v3 答案</button>
          </div>}
          <dl className="runtime-facts">
            <div><dt><Cpu />查找方式</dt><dd>{strategies.find((item) => item.id === (response?.strategy ?? strategy))?.label}</dd></div>
            <div><dt><Clock3 />查找耗时</dt><dd>{response ? `${response.latencyMs} 毫秒` : '—'}</dd></div>
            <div><dt><ServerCog />本地检索模型调用</dt><dd>{response?.remoteCalls ?? 0} 次</dd></div>
            {task?.state === 'completed' && <div><dt><Cpu />实际调用</dt><dd>Planner {(task.result as AnswerResult)?.usage?.planner?.calls ?? 0} 次 · Reader {(task.result as AnswerResult)?.usage?.reader?.calls ?? 0} 次</dd></div>}
          </dl>
        </aside>
      </section>

      {task && <PaidTaskPanel task={task} events={events} token={token} onToken={setToken} busy={taskBusy}
        onConfirm={async () => { setTaskBusy(true); try { setTask(await api.confirmTask(task.id, token)) } catch (reason) { setError(reason instanceof Error ? reason.message : '确认失败') } finally { setTaskBusy(false) } }}
        onResume={async () => { setTaskBusy(true); try { setTask(await api.resumeTask(task.id)) } catch (reason) { setError(reason instanceof Error ? reason.message : '恢复失败') } finally { setTaskBusy(false) } }}
        onCancel={async () => { setTaskBusy(true); try { setTask(await api.cancelTask(task.id)) } catch (reason) { setError(reason instanceof Error ? reason.message : '取消失败') } finally { setTaskBusy(false) } }} />}

      {task?.state === 'completed' && <section className="answer-detail">
        <div><span className="section-kicker">引用证据</span>{(task.result as AnswerResult)?.citationAudit && <p className={`citation-audit ${(task.result as AnswerResult).citationAudit?.valid ? 'valid' : 'invalid'}`}>{(task.result as AnswerResult).citationAudit?.valid ? '引用片段均能对应检索证据' : `有 ${(task.result as AnswerResult).citationAudit?.unmatched.length} 条引用无法自动对应证据，请人工核对`}</p>}{(task.result as AnswerResult)?.citations?.map((citation) => <article key={`${citation.number}-${citation.pid}`}><b>[{citation.number}] {citation.title}</b><small className="result-source">{citation.source || libraryDocs.find((item) => item.pid === citation.pid)?.source || '来源文件未记录'} · 段落 {citation.pid}</small><p>{citation.text}</p></article>)}</div>
        <div><span className="section-kicker">图检索轨迹 · {(task.result as AnswerResult)?.graphRetrieval?.strategy ?? 'unknown'}</span>
          {(task.result as AnswerResult)?.graphRetrieval?.fallbackReason && <p>{(task.result as AnswerResult).graphRetrieval?.fallbackReason}</p>}
          <pre>{JSON.stringify((task.result as AnswerResult)?.graphRetrieval?.rounds ?? [], null, 2)}</pre>
          <span className="section-kicker">Planner 规划轨迹</span><pre>{JSON.stringify((task.result as AnswerResult)?.plannerTrace ?? [], null, 2)}</pre></div>
      </section>}

      <details className="experiment-tools">
        <summary><Activity size={17} />实验人员工具 <span>{activeRuns.length} 个任务进行中</span></summary>
        <div className="run-monitor">
          <div className="monitor-heading"><div><strong>算法评测运行记录</strong></div><small>每 5 秒读取真实日志</small></div>
          <div className="run-table" role="table">
            <div className="run-row run-head" role="row"><span>运行</span><span>配置</span><span>进度</span><span>状态</span></div>
            {runs.slice(0, 6).map((run) => (
              <div className="run-row" role="row" key={run.id}>
                <span><strong>{run.workspace.replace('data_', '')}</strong><small>{run.id}</small></span>
                <span>{run.config || '—'}</span>
                <span className="progress-cell"><i><b style={{ width: `${run.progress}%` }} /></i><em>{run.completed}/{run.total}</em></span>
                <span className={`run-state ${run.state}`}>{stateLabels[run.state] ?? run.state}</span>
              </div>
            ))}
            {!runs.length && <div className="run-empty">暂无实验运行记录</div>}
          </div>
        </div>
      </details>
    </div>
  )
}
