import { useCallback, useEffect, useMemo, useState } from 'react'
import { Boxes, ChevronLeft, ChevronRight, CircleAlert, Database, Expand, FileStack, Filter, FolderOpen, GitCompare, History, List, Minimize2, Network, RefreshCw, RotateCcw, Search, Upload } from 'lucide-react'
import { api } from '../api'
import { GraphCanvas } from '../components/GraphCanvas'
import { PaidTaskPanel } from '../components/PaidTaskPanel'
import { WorkspaceSelect } from '../components/WorkspaceSelect'
import type { GraphEdge, GraphNode, GraphProvenance, GraphReview, GraphSnapshot, GraphVersion, TaskEvent, VersionDiff, WebTask, Workspace } from '../types'

const fmt = new Intl.NumberFormat('zh-CN')

export function GraphBuilder() {
  const [workspaces, setWorkspaces] = useState<Workspace[]>([])
  const [workspace, setWorkspace] = useState('')
  const [query, setQuery] = useState('')
  const [graph, setGraph] = useState<GraphSnapshot>()
  const [selected, setSelected] = useState<GraphNode>()
  const [selectedEdge, setSelectedEdge] = useState<GraphEdge>()
  const [provenance, setProvenance] = useState<GraphProvenance[]>([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [showUpload, setShowUpload] = useState(false)
  const [libraryName, setLibraryName] = useState('我的资料库')
  const [fileText, setFileText] = useState('')
  const [fileName, setFileName] = useState('')
  const [selectedFiles, setSelectedFiles] = useState<File[]>([])
  const [uploading, setUploading] = useState(false)
  const [url, setUrl] = useState('')
  const [task, setTask] = useState<WebTask>()
  const [events, setEvents] = useState<TaskEvent[]>([])
  const [token, setToken] = useState('')
  const [taskBusy, setTaskBusy] = useState(false)
  const [versions, setVersions] = useState<GraphVersion[]>([])
  const [diff, setDiff] = useState<VersionDiff>()
  const [review, setReview] = useState<GraphReview>()
  const [readerMode, setReaderMode] = useState(false)

  useEffect(() => {
    api.workspaces().then((items) => {
      setWorkspaces(items)
      const preferred = items.find((item) => item.source === 'user' && item.hasGraph)
        ?? items.find((item) => item.hasGraph)
        ?? items.find((item) => item.source === 'user')
        ?? items[0]
      if (preferred) setWorkspace(preferred.id)
    }).catch((reason: Error) => setError(reason.message))
  }, [])

  const loadGraph = useCallback(async (search: string, offset = 0, selectedNode?: GraphNode) => {
    if (!workspace) return
    setLoading(true)
    setError('')
    setSelectedEdge(undefined)
    try {
      const next = await api.graph(workspace, search, offset)
      setGraph(next)
      setSelected(selectedNode
        ? next.nodes.find((node) => node.id === selectedNode.id) ?? selectedNode
        : undefined)
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : '图谱读取失败')
    } finally {
      setLoading(false)
    }
  }, [workspace])

  const clearGraphSearch = useCallback(() => {
    setQuery('')
    setSelected(undefined)
    setSelectedEdge(undefined)
    void loadGraph('', 0)
  }, [loadGraph])
  const selectGraphNode = useCallback((node: GraphNode) => {
    setSelected(node)
    setSelectedEdge(undefined)
  }, [])
  const selectCanvasElement = useCallback((node?: GraphNode, edge?: GraphEdge) => {
    setSelected(node)
    setSelectedEdge(edge)
  }, [])
  const expandGraphNode = useCallback((node: GraphNode) => {
    setQuery(node.label)
    setSelectedEdge(undefined)
    void loadGraph(node.label, 0, node)
  }, [loadGraph])

  const current = useMemo(() => workspaces.find((item) => item.id === workspace), [workspace, workspaces])
  const selectedRelations = useMemo(() => {
    if (!selected || selected.type !== 'entity') return []
    const label = selected.label.toLocaleLowerCase()
    return (review?.items ?? []).filter((item) =>
      item.subject.toLocaleLowerCase() === label || item.object.toLocaleLowerCase() === label)
  }, [review, selected])
  const directoryOffset = graph?.overviewOffset ?? 0
  const directoryTotal = graph?.overviewTotal ?? graph?.matches.length ?? 0
  const pageSize = graph?.overviewLimit ?? 24
  const graphFocus = graph?.nodes.find((node) => node.focus)
  const quickSwitchNodes = graph?.nodes.filter((node) => node.id !== graphFocus?.id) ?? []

  useEffect(() => {
    let cancelled = false
    if (!workspace || !selected) {
      setProvenance([])
      return
    }
    const pids = selected.type === 'paragraph'
      ? [selected.id.replace(/^p:/, '')]
      : [...new Set([...(selected.sourcePids ?? []), ...selectedRelations.flatMap((item) => item.pids)])].slice(0, 8)
    if (!pids.length) {
      setProvenance([])
      return
    }
    void Promise.all(pids.map((pid) => api.graphProvenance(workspace, pid)))
      .then((rows) => { if (!cancelled) setProvenance(rows) })
      .catch(() => { if (!cancelled) setProvenance([]) })
    return () => { cancelled = true }
  }, [workspace, selected, selectedRelations])

  const refreshWorkspaces = useCallback(async () => {
    const items = await api.workspaces()
    setWorkspaces(items)
    return items
  }, [])

  const refreshVersions = useCallback(async () => {
    if (!workspace) return
    setVersions(await api.versions(workspace))
  }, [workspace])

  useEffect(() => {
    setTask(undefined); setEvents([]); setToken(''); setDiff(undefined)
    void refreshVersions().catch(() => setVersions([]))
    setReview(undefined)
  }, [workspace, refreshVersions])

  useEffect(() => {
    if (!workspace || !current?.hasGraph) return
    const query = selected?.type === 'entity' ? selected.label : ''
    void api.graphReview(workspace, query).then(setReview).catch(() => setReview(undefined))
  }, [workspace, current?.hasGraph, task?.state, selected?.id, selected?.label, selected?.type])

  useEffect(() => {
    if (!task || !['queued', 'running'].includes(task.state)) return
    const timer = window.setInterval(async () => {
      try {
        const [next, nextEvents] = await Promise.all([api.task(task.id), api.taskEvents(task.id)])
        setTask(next); setEvents(nextEvents)
        if (next.state === 'completed') {
          await refreshWorkspaces(); await refreshVersions(); await loadGraph('')
        }
      } catch (reason) { setError(reason instanceof Error ? reason.message : '任务状态读取失败') }
    }, 2000)
    return () => window.clearInterval(timer)
  }, [task, loadGraph, refreshVersions, refreshWorkspaces])

  useEffect(() => {
    if (!workspace || !current) return
    if (!current.hasGraph) {
      setGraph(undefined)
      setSelected(undefined)
      setError('')
      setLoading(false)
      return
    }
    void loadGraph('')
  }, [workspace, current, loadGraph])

  return (
    <div className={`module-page kg-page${readerMode ? ' reader-mode' : ''}`}>
      <section className="module-heading">
        <div>
          <span className="eyebrow">第一步 · 整理资料</span>
          <h1>知识图谱管理</h1>
          <p>上传资料、构建可追溯知识图谱，并通过不可变版本安全更新。免费模型任务会自动开始。</p>
        </div>
        <WorkspaceSelect items={workspaces} value={workspace} onChange={setWorkspace} />
      </section>

      <section className="simple-steps">
        <div className="simple-step active"><b>1</b><span><strong>选择资料</strong><small>上传自己的 TXT / Markdown / JSON / CSV / PDF / DOCX 文件</small></span></div>
        <div className="simple-step"><b>2</b><span><strong>查看知识关系</strong><small>系统展示资料里的人物、地点、作品及它们的联系</small></span></div>
        <div className="simple-step"><b>3</b><span><strong>用于问答</strong><small>切换到“智能问答”，直接向选中的资料库提问</small></span></div>
        <button className="upload-action" onClick={() => setShowUpload((value) => !value)}><Upload size={16} />上传我的资料</button>
      </section>

      {showUpload && <form className="upload-panel" onSubmit={async (event) => {
        event.preventDefault()
        if (!selectedFiles.length && (!fileText.trim() || !fileName.trim())) return
        setUploading(true); setError('')
        try {
          const created = selectedFiles.length
            ? await api.uploadWorkspace(libraryName, selectedFiles)
            : await api.createWorkspace(libraryName, [{ name: fileName, text: fileText }])
          setWorkspaces((items) => [...items, created]); setWorkspace(created.id); setShowUpload(false); setFileText(''); setSelectedFiles([])
        } catch (reason) { setError(reason instanceof Error ? reason.message : '资料上传失败') }
        finally { setUploading(false) }
      }}>
        <div><strong>建立我的资料库</strong><p>解析和本地索引免费；生成知识图谱时才会单独确认在线模型费用。</p></div>
        <label>资料库名称<input value={libraryName} onChange={(event) => setLibraryName(event.target.value)} /></label>
        <label>选择资料文件<input type="file" accept=".txt,.md,.json,.jsonl,.csv,.html,.htm,.pdf,.docx,.zip" multiple onChange={(event) => {
          setSelectedFiles(Array.from(event.target.files ?? [])); setFileText('')
        }} /></label>
        {selectedFiles.length > 0 && <p className="selected-files">已选择 {selectedFiles.length} 个文件：{selectedFiles.map((file) => file.name).join('、')}</p>}
        <details className="paste-content"><summary>或者粘贴文本内容</summary>
          <label>文件名称<input value={fileName} onChange={(event) => setFileName(event.target.value)} placeholder="例如：产品说明.md" /></label>
          <label>文件内容<textarea value={fileText} onChange={(event) => { setFileText(event.target.value); setSelectedFiles([]) }} rows={5} placeholder="把 TXT 或 Markdown 内容粘贴到这里" /></label>
        </details>
        <button className="primary-action" disabled={uploading || (!selectedFiles.length && (!fileText.trim() || !fileName.trim()))}>{uploading ? '正在建立资料库…' : '建立资料库'}</button>
      </form>}

      {current?.source === 'benchmark' && <div className="notice-banner"><FolderOpen size={17} /><span><strong>这是示例测试集</strong>　用于复现实验结果，不是用户上传的资料。要使用自己的内容，请点击“上传我的资料”。</span></div>}

      {current?.source === 'user' && <section className="library-actions">
        <div><strong>扩充当前资料库</strong><small>支持 TXT、Markdown、HTML、PDF、DOCX 和安全 ZIP；追加后自动重建本地检索索引。</small></div>
        <label className="file-action"><Upload size={15} />追加文件<input type="file" multiple accept=".txt,.md,.json,.jsonl,.csv,.html,.htm,.pdf,.docx,.zip" onChange={async (event) => {
          const files = Array.from(event.target.files ?? []); if (!files.length) return
          setUploading(true); setError('')
          try { const updated = await api.appendFiles(workspace, files); await refreshWorkspaces(); setWorkspaces((items) => items.map((item) => item.id === updated.id ? updated : item)) }
          catch (reason) { setError(reason instanceof Error ? reason.message : '追加文件失败') }
          finally { setUploading(false); event.target.value = '' }
        }} /></label>
        <form onSubmit={async (event) => {
          event.preventDefault(); if (!url.trim()) return
          setUploading(true); setError('')
          try { await api.importUrl(workspace, url.trim()); setUrl(''); await refreshWorkspaces() }
          catch (reason) { setError(reason instanceof Error ? reason.message : '网页导入失败') }
          finally { setUploading(false) }
        }}><input type="url" value={url} onChange={(event) => setUrl(event.target.value)} placeholder="https://example.com/article" /><button disabled={uploading || !url.trim()}>导入网页</button></form>
      </section>}

      <section className="metric-strip" aria-label="资料处理状态">
        <div><FileStack /><span>原文段落</span><strong>{fmt.format(current?.paragraphs ?? 0)}</strong></div>
        <div><Boxes /><span>可检索内容</span><strong>{fmt.format(current?.chunks ?? 0)}</strong></div>
        <div><Database /><span>已分析内容</span><strong>{fmt.format(current?.extractedChunks ?? 0)}</strong></div>
        <div><Network /><span>知识对象</span><strong>{fmt.format(graph?.totalNodes ?? 0)}</strong></div>
        <div><Filter /><span>知识关系</span><strong>{fmt.format(graph?.totalEdges ?? 0)}</strong></div>
      </section>

      <section className={`kg-workbench${readerMode ? ' reader-mode' : ''}`}>
        <aside className="control-rail">
          <div className="rail-title"><span>查看资料关系</span><button className="icon-button" disabled={!current?.hasGraph} onClick={() => loadGraph(query)} title="刷新"><RefreshCw size={15} /></button></div>
          <form onSubmit={(event) => { event.preventDefault(); void loadGraph(query, 0) }} className="search-field">
            <Search size={16} />
            <input disabled={!current?.hasGraph} value={query} onChange={(event) => setQuery(event.target.value)} placeholder="输入人物、地点或实体名称" />
            <button type="submit" disabled={!current?.hasGraph || !query.trim()}>搜索</button>
          </form>
          {current?.hasGraph && <div className="graph-overview-bar">
            <button type="button" className={!query.trim() ? 'active' : ''}
              onClick={clearGraphSearch}><List size={16} />实体总览</button>
            <span>{fmt.format(graph?.totalNodes ?? 0)} 个实体</span>
          </div>}
          {current?.hasGraph && graph && graph.query.trim() === query.trim()
            && graph.matches.length > 0 && <div className="graph-match-list">
            <span className="section-kicker">{query ? `搜索结果（${fmt.format(directoryTotal)}）` : '高关联实体'}</span>
            {graph.matches.map((match) => <button type="button" key={match.id}
              className={selected?.id === match.id ? 'active' : ''}
              onClick={() => selectGraphNode(graph.nodes.find((node) => node.id === match.id) ?? { ...match, type: 'entity' })}>
              <span>{match.label}</span><small>{match.degree} 条关系</small>
            </button>)}
            {directoryTotal > pageSize && <div className="graph-pagination">
              <button type="button" disabled={directoryOffset <= 0}
                onClick={() => void loadGraph(query, Math.max(0, directoryOffset - pageSize))}
                title="上一页"><ChevronLeft size={16} /></button>
              <span>{Math.floor(directoryOffset / pageSize) + 1} / {Math.ceil(directoryTotal / pageSize)}</span>
              <button type="button" disabled={directoryOffset + pageSize >= directoryTotal}
                onClick={() => void loadGraph(query, directoryOffset + pageSize)}
                title="下一页"><ChevronRight size={16} /></button>
            </div>}
          </div>}
          {current?.hasGraph && query && graph && graph.query.trim() === query.trim()
            && !graph.matches.length && <p className="graph-no-matches">没有找到实体，请换一个关键词。</p>}
          {current?.hasGraph && !!query.trim() && graph?.query.trim() === query.trim() && quickSwitchNodes.length > 0 &&
            <div className="graph-neighbor-list">
              <span className="section-kicker">当前关系图中的实体</span>
              {quickSwitchNodes.map((node) => <button key={node.id} type="button"
                className={selected?.id === node.id ? 'active' : ''}
                onClick={() => selectGraphNode(node)}>
                <span>{node.label}</span><small>{node.degree}</small>
              </button>)}
            </div>}
          <div className="legend-list">
            <div><i className="legend-dot entity" />节点：资料中抽取出的对象</div>
            <div>{graph?.edgeSource === 'triples'
              ? '连线：由原文抽取的关系；点选关系查看来源'
              : '连线：图索引中的实体关联；旧索引没有逐边关系标签'}</div>
          </div>
          <div className="pipeline-block graph-help"><span className="section-kicker">浏览图谱</span><p>点击实体只查看详情，不会改变当前画布。需要切换到局部关系图时，在右侧详情中选择“展开一跳关系”。</p></div>
          <button className="paid-action" disabled={current?.source !== 'user' || taskBusy} onClick={async () => {
            setTaskBusy(true); setError('')
            try { const next = await api.proposeGraph(workspace); setTask(next); setEvents(await api.taskEvents(next.id)); setToken('') }
            catch (reason) { setError(reason instanceof Error ? reason.message : '无法创建建图任务') }
            finally { setTaskBusy(false) }
          }}><Network size={16} />分析资料并生成图谱</button>
          <p className="rail-note">只允许用户资料库。免费模型会自动开始；选择其他模型时，系统会先显示费用确认。</p>
        </aside>

        <div className="graph-stage">
          <div className="stage-toolbar">
            <span>{graph?.view === 'ego' ? `“${graph.query}” 的一跳关系` : query ? `“${query}” 的搜索建议` : `知识图谱总览 · ${fmt.format(graph?.totalNodes ?? 0)} 个实体 / ${fmt.format(graph?.totalEdges ?? 0)} 条关联`}</span>
            <div className="stage-toolbar-actions">
              <span>{graph?.nodes.length ? graph.view === 'ego'
                ? graph.edgeSource === 'triples' ? '点节点看详情 · 点连线看关系证据' : '点节点看详情 · 点连线高亮关联'
                : '点击节点查看详情；画布保持不变'
                : '选择一个实体开始探索'}</span>
              {graph?.view === 'ego' && <button type="button" className="return-overview" onClick={clearGraphSearch}>
                <List size={16} />返回实体总览
              </button>}
              <button type="button" className="reader-mode-toggle" onClick={() => setReaderMode((value) => !value)}>
                {readerMode ? <Minimize2 size={16} /> : <Expand size={16} />}
                {readerMode ? '退出专注阅览' : '专注阅览'}
              </button>
            </div>
          </div>
          {!current?.hasGraph && <div className="graph-empty-state"><Network size={38} /><strong>{current?.graphStale ? '资料已更新，需要重新生成图谱' : '资料已上传，可以开始检索'}</strong><p>{current?.graphStale ? '当前图谱与资料库内容不一致，系统已停用旧图检索。重新建图完成后会恢复图检索和图谱浏览。' : '当前资料库还没有生成知识图谱。你可以直接到“智能问答”查找原文；生成图谱需要在线模型分析，当前不会自动调用或产生费用。'}</p></div>}
          {current?.hasGraph && loading && <div className="stage-message"><RefreshCw className="spin" />正在装载知识关系</div>}
          {!loading && error && <div className="stage-message error"><CircleAlert />{error}</div>}
          {current?.hasGraph && !loading && !error && graph && !graph.nodes.length && <div className="graph-empty-state">
            <Network size={38} /><strong>{query ? '选择左侧候选实体' : '从一个实体开始'}</strong>
            <p>{query ? '选择左侧候选可先查看关系与原文；确认实体后，再用右侧“展开一跳关系”切换画布。' : '搜索人物、地点或主题，或从左侧常见实体中选择。点选只查看详情；展开一跳关系才会切换画布。'}</p>
          </div>}
          {current?.hasGraph && !loading && !error && !!graph?.nodes.length && <GraphCanvas graph={graph} query={graph?.query} selectedId={selected?.id} onSelect={selectCanvasElement} />}
        </div>

        <aside className="inspector">
          <span className="section-kicker">选中内容</span>
          {!current?.hasGraph ? (
            <div className="empty-inspector"><FileStack size={34} /><strong>下一步：去智能问答</strong><span>上传内容已经建立本地搜索索引</span></div>
          ) : selected ? (
            <>
              <div className={`node-type ${selected.type}`}>{selected.type === 'entity' ? '资料中的对象' : '原文段落'}</div>
              <h2>{selected.label}</h2>
              {selected.type === 'entity' && <button type="button" className="expand-entity-action" onClick={() => expandGraphNode(selected)}>
                <Network size={16} />{graph?.view === 'ego' && graphFocus?.id === selected.id ? '刷新此实体的一跳关系' : '展开一跳关系'}
              </button>}
              <dl>
                {selected.type === 'entity' && <div><dt>关联关系</dt><dd>{selectedRelations.length} 条可追溯三元组</dd></div>}
                <div><dt>它和多少内容有关</dt><dd>{selected.degree} 个连接</dd></div>
                <div><dt>所在资料库</dt><dd>{current?.label}</dd></div>
              </dl>
              {selectedEdge && <section className="inspector-section selected-edge-detail">
                <h3>当前选中的关系</h3>
                <strong>{graph?.nodes.find((node) => node.id === selectedEdge.source)?.label ?? selectedEdge.source}
                  {' · '}{selectedEdge.relation || '存在关联'}{' · '}
                  {graph?.nodes.find((node) => node.id === selectedEdge.target)?.label ?? selectedEdge.target}</strong>
                {selectedEdge.relation
                  ? <small>这条关系来自图谱抽取；下方列出可追溯的原文证据。</small>
                  : <small>当前图索引未保存这条关系的类型标签；可查看关联实体及已绑定原文。</small>}
              </section>}
              {selected.type === 'entity' && <section className="inspector-section">
                <h3>关系与证据</h3>
                {selectedRelations.length ? selectedRelations.map((item, index) => <article className="relation-detail" key={`${item.subject}-${item.relation}-${item.object}-${index}`}>
                  <strong>{item.subject} · {item.relation} · {item.object}</strong>
                  <small>置信度 {Math.round(item.confidence * 100)}% · 支持片段 {item.supportCount}</small>
                  <div>{item.pids.map((pid) => <button className="source-link" key={pid} onClick={() => {
                    setSelectedEdge(undefined)
                    setSelected(graph?.nodes.find((node) => node.id === `p:${pid}`) ?? { id: `p:${pid}`, label: pid, type: 'paragraph', degree: 0 })
                  }}>查看来源 {pid}</button>)}</div>
                </article>) : <p className="inspector-empty-note">该对象暂无可展示的关系证据。</p>}
              </section>}
              <section className="inspector-section">
                <h3>{selected.type === 'paragraph' ? '原文来源' : '来源段落'}</h3>
                {provenance.length ? provenance.map((source) => <article className="source-detail" key={source.pid}>
                  <strong>{source.title || source.pid}</strong>
                  {source.source && <small>{source.source}</small>}
                  <p>{source.sentences.join(' ') || '该来源段落没有可显示的文本。'}</p>
                </article>) : <p className="inspector-empty-note">{selected.type === 'entity' ? '暂无已绑定的原文段落。' : '正在读取原文，或该段落已不可用。'}</p>}
              </section>
            </>
          ) : (
            <div className="empty-inspector">
              <Network size={34} />
              <strong>选择一个节点</strong>
              <span>点击实体查看关系和原文证据</span>
            </div>
          )}
        </aside>
      </section>

      {task && <PaidTaskPanel task={task} events={events} token={token} onToken={setToken} busy={taskBusy}
        onConfirm={async () => { setTaskBusy(true); try { setTask(await api.confirmTask(task.id, token)) } catch (reason) { setError(reason instanceof Error ? reason.message : '确认失败') } finally { setTaskBusy(false) } }}
        onResume={async () => { setTaskBusy(true); try { setTask(await api.resumeTask(task.id)) } catch (reason) { setError(reason instanceof Error ? reason.message : '恢复失败') } finally { setTaskBusy(false) } }}
        onCancel={async () => { setTaskBusy(true); try { setTask(await api.cancelTask(task.id)) } catch (reason) { setError(reason instanceof Error ? reason.message : '取消失败') } finally { setTaskBusy(false) } }} />}

      {current?.source === 'user' && <section className="version-panel">
        <div className="version-heading"><span><History size={17} /><strong>知识图谱版本</strong></span><small>每次建图生成不可变快照，回滚只切换当前生效版本。</small></div>
        {!versions.length ? <p className="version-empty">尚未生成图谱版本。</p> : versions.map((version, index) => <div className="version-row" key={version.id}>
          <span><strong>{version.id}</strong><small>{new Date(version.createdAt * 1000).toLocaleString('zh-CN')} · {version.model}</small></span>
          {version.active ? <b>当前版本</b> : <button onClick={async () => { await api.rollback(workspace, version.id); await refreshVersions(); await refreshWorkspaces(); await loadGraph('') }}><RotateCcw size={14} />回滚</button>}
          {index < versions.length - 1 && <button title="与前一版本比较" onClick={async () => setDiff(await api.diffVersions(workspace, versions[index + 1].id, version.id))}><GitCompare size={14} />比较</button>}
        </div>)}
        {diff && <div className="version-diff"><strong>{diff.left} → {diff.right}</strong><span>节点 +{diff.nodesAdded} / -{diff.nodesRemoved}</span><span>关系 +{diff.edgesAdded} / -{diff.edgesRemoved}</span></div>}
      </section>}
      {current?.hasGraph && review && <section className="version-panel review-panel">
        <div className="version-heading"><span><Filter size={17} /><strong>抽取审核</strong></span><small>每条关系都保留支持段落；同一主语和关系出现多个对象时标记为待审核冲突。</small></div>
        {review.conflicts.length > 0 ? review.conflicts.slice(0, 8).map((item) => <div className="version-diff" key={`${item.subject}-${item.relation}`}><strong>{item.subject}</strong><span>{item.relation}</span><span>{item.objects.join(' / ')}</span></div>) : <p className="version-empty">暂无自动发现的冲突关系。</p>}
        {review.items.slice(0, 6).map((item) => <div className="version-row" key={`${item.subject}-${item.relation}-${item.object}`}><span><strong>{item.subject} · {item.relation} · {item.object}</strong><small>支持 {item.supportCount} 个片段 · 置信度 {Math.round(item.confidence * 100)}%</small></span><b>{item.pids.length} 个来源</b></div>)}
      </section>}
    </div>
  )
}
