import { AlertTriangle, CheckCircle2, Clock3, Play, RefreshCw, RotateCcw, ShieldCheck } from 'lucide-react'
import type { TaskEvent, Usage, WebTask } from '../types'

type Props = {
  task: WebTask
  events: TaskEvent[]
  token: string
  onToken: (value: string) => void
  onConfirm: () => void
  onResume: () => void
  onCancel?: () => void
  busy?: boolean
}

const labels: Record<string, string> = {
  proposed: '等待确认', queued: '已排队', running: '正在执行', completed: '已完成',
  failed: '执行失败', interrupted: '已中断', cancelled: '已取消',
}

export function PaidTaskPanel({ task, events, token, onToken, onConfirm, onResume, onCancel, busy }: Props) {
  const range = task.estimate.estimatedCostUsd
  const terminal = ['completed', 'failed', 'cancelled'].includes(task.state)
  const resultUsage = task.result && 'usage' in task.result ? task.result.usage as Record<string, unknown> : undefined
  const plannerUsage = resultUsage?.planner as Usage | undefined
  const readerUsage = resultUsage?.reader as Usage | undefined
  const answerCalls = (plannerUsage?.calls ?? 0) + (readerUsage?.calls ?? 0)
  const answerInput = plannerUsage?.inputTokens != null && readerUsage?.inputTokens != null
    ? plannerUsage.inputTokens + readerUsage.inputTokens : null
  const answerOutput = plannerUsage?.outputTokens != null && readerUsage?.outputTokens != null
    ? plannerUsage.outputTokens + readerUsage.outputTokens : null
  const answerTokenCalls = (plannerUsage?.tokenUsageCalls ?? 0) + (readerUsage?.tokenUsageCalls ?? 0)
  const answerCostCalls = (plannerUsage?.costUsageCalls ?? 0) + (readerUsage?.costUsageCalls ?? 0)
  const combinedAnswerUsage: Usage | undefined = plannerUsage || readerUsage ? {
    calls: answerCalls,
    failed: (plannerUsage?.failed ?? 0) + (readerUsage?.failed ?? 0),
    inputTokens: answerInput,
    outputTokens: answerOutput,
    tokenUsageCalls: answerTokenCalls,
    tokenUsageStatus: answerTokenCalls === answerCalls ? 'complete' : answerTokenCalls ? 'partial' : 'unavailable',
    actualCostUsd: plannerUsage?.actualCostUsd != null && readerUsage?.actualCostUsd != null
      ? plannerUsage.actualCostUsd + readerUsage.actualCostUsd : null,
    reportedCostUsd: (plannerUsage?.reportedCostUsd ?? 0) + (readerUsage?.reportedCostUsd ?? 0),
    costUsageCalls: answerCostCalls,
    costUsageStatus: answerCostCalls === answerCalls ? 'complete' : answerCostCalls ? 'partial' : 'unavailable',
  } : undefined
  const usage = task.kind === 'answer' && task.state === 'completed'
    ? combinedAnswerUsage ?? task.usage : task.usage ?? combinedAnswerUsage ?? resultUsage as Usage | undefined
  const usageCost = usage?.actualCostUsd
  const costLabel = usage?.costUsageStatus === 'unavailable' || usage?.costUsageStatus === 'partial'
    ? '实际费用未能完整追溯'
    : typeof usageCost === 'number' ? `实际费用 US$${usageCost.toFixed(6)}` : '实际费用未知'
  const tokenLabel = usage?.tokenUsageStatus === 'complete' || usage?.tokenUsageStatus === 'legacy_counter'
    ? `输入 ${usage.inputTokens ?? 0} · 输出 ${usage.outputTokens ?? 0} tokens`
    : `Token 未记录（已记录 ${usage?.tokenUsageCalls ?? 0}/${usage?.calls ?? 0} 次）`
  return <section className="task-panel">
    <div className="task-summary">
      <div><ShieldCheck size={18} /><span><strong>{labels[task.state] ?? task.state}</strong><small>任务 {task.id}</small></span></div>
      <b>{task.progress ?? 0}%</b>
    </div>
    <div className="task-progress"><i style={{ width: `${task.progress ?? 0}%` }} /></div>
    {usage && <div className="task-usage" aria-live="polite">
      <span>模型调用 {usage.calls ?? 0} 次{plannerUsage || readerUsage ? `（Planner ${plannerUsage?.calls ?? 0} · Reader ${readerUsage?.calls ?? 0}）` : ''}</span><span>{tokenLabel}</span><span>{costLabel}</span>
    </div>}
    {task.state === 'proposed' && <div className="confirm-box">
      <div><AlertTriangle size={17} /><span><strong>确认后才会调用在线模型</strong><small>{range ? `费用粗估 US$${range.low.toFixed(4)}–${range.high.toFixed(4)}，并非服务商报价。` : '未配置该模型单价，无法可靠估算费用；请先核对服务商价格和预算。'} {typeof task.estimate.remoteCalls === 'number' && `预计约 ${task.estimate.remoteCalls} 次批量请求。`}</small></span></div>
      <label>输入确认码 <code>{task.confirmationToken}</code><input value={token} onChange={(event) => onToken(event.target.value)} placeholder="输入上方确认码" /></label>
      <button className="primary-action" type="button" disabled={busy || token.trim().toUpperCase() !== task.confirmationToken} onClick={onConfirm}><Play size={15} />确认并执行</button>
    </div>}
    {(task.state === 'interrupted' || task.state === 'failed') && <div className="task-error">
      <span>{task.error}</span><button type="button" disabled={busy} onClick={onResume}><RotateCcw size={15} />从缓存恢复</button>
    </div>}
    {(task.state === 'queued' || task.state === 'running') && onCancel && <div className="task-actions">
      <button type="button" disabled={busy} onClick={onCancel}>取消任务</button>
      <span>任务在后台运行，取消会保留已经完成的缓存。</span>
    </div>}
    <div className="event-stream">
      <div><Clock3 size={14} /><strong>任务日志</strong><small>{terminal ? '记录已落盘' : '每 2 秒自动更新'}</small></div>
      {events.slice(-8).reverse().map((event, index) => <p key={`${event.ts}-${index}`}><time>{new Date(event.ts * 1000).toLocaleTimeString('zh-CN')}</time><span>{event.message || event.event}</span>{typeof event.completed === 'number' && <b>{event.completed}/{String(event.total ?? '?')}</b>}</p>)}
      {!events.length && <p><RefreshCw className="spin" size={13} /><span>正在读取任务记录</span></p>}
      {task.state === 'completed' && <p className="event-success"><CheckCircle2 size={14} /><span>任务已完整结束</span></p>}
    </div>
  </section>
}
