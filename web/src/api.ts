import type { GraphProvenance, GraphReview, GraphSnapshot, GraphVersion, LibraryDocumentsResponse, RunSummary, SearchResponse, TaskEvent, UploadDocument, VersionDiff, WebTask, Workspace } from './types'

async function getJson<T>(url: string, init?: RequestInit): Promise<T> {
  const pathPrefix = import.meta.env.DEV ? ''
    : window.location.pathname === '/kg' || window.location.pathname.startsWith('/kg/') ? '/kg' : ''
  const response = await fetch(`${pathPrefix}${url}`, init)
  if (!response.ok) {
    const message = await response.text()
    if (response.status >= 500 && (!message || message.trim() === 'Internal Server Error')) {
      throw new Error('服务暂时无法完成此请求。请重试；若持续出现，请在构建任务中查看失败详情。')
    }
    throw new Error(message || `Request failed: ${response.status}`)
  }
  return response.json() as Promise<T>
}

export const api = {
  authMe: () => getJson<{ authenticated: boolean; username?: string | null }>('/api/auth/me'),
  login: (username: string, password: string) => getJson<{ authenticated: boolean; username: string }>('/api/auth/login', {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ username, password }),
  }),
  logout: () => getJson<{ authenticated: boolean }>('/api/auth/logout', { method: 'POST' }),
  workspaces: () => getJson<Workspace[]>('/api/workspaces'),
  createWorkspace: (name: string, documents: UploadDocument[]) =>
    getJson<Workspace>('/api/workspaces', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ name, documents }),
    }),
  renameWorkspace: (workspace: string, label: string) => getJson<Workspace>(`/api/workspaces/${encodeURIComponent(workspace)}`, {
    method: 'PATCH', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ label }),
  }),
  archiveWorkspace: (workspace: string) => getJson<Workspace>(`/api/workspaces/${encodeURIComponent(workspace)}/archive`, { method: 'POST' }),
  deleteWorkspace: (workspace: string) => getJson<{ deleted: string }>(`/api/workspaces/${encodeURIComponent(workspace)}?confirm=true`, { method: 'DELETE' }),
  uploadWorkspace: (name: string, files: File[]) => {
    const body = new FormData()
    body.append('name', name)
    files.forEach((file) => body.append('files', file))
    return getJson<Workspace>('/api/workspaces/upload', { method: 'POST', body })
  },
  appendFiles: (workspace: string, files: File[]) => {
    const body = new FormData()
    files.forEach((file) => body.append('files', file))
    return getJson<Workspace>(`/api/workspaces/${encodeURIComponent(workspace)}/upload`, { method: 'POST', body })
  },
  importUrl: (workspace: string, url: string) => getJson<Workspace>(`/api/workspaces/${encodeURIComponent(workspace)}/url`, {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ url }),
  }),
  graph: (workspace: string, query = '', offset = 0) =>
    getJson<GraphSnapshot>(`/api/workspaces/${encodeURIComponent(workspace)}/graph?limit=20&offset=${offset}&query=${encodeURIComponent(query)}`),
  graphReview: (workspace: string, query = '') =>
    getJson<GraphReview>(`/api/workspaces/${encodeURIComponent(workspace)}/graph/review?limit=100&query=${encodeURIComponent(query)}`),
  graphProvenance: (workspace: string, pid: string) =>
    getJson<GraphProvenance>(`/api/workspaces/${encodeURIComponent(workspace)}/graph/provenance/${encodeURIComponent(pid)}`),
  documents: (workspace: string) =>
    getJson<LibraryDocumentsResponse>(`/api/workspaces/${encodeURIComponent(workspace)}/documents?limit=100`),
  runs: () => getJson<RunSummary[]>('/api/runs?limit=12'),
  search: (workspace: string, query: string, strategy: string, topK: number) =>
    getJson<SearchResponse>('/api/search', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ workspace, query, strategy, topK }),
    }),
  proposeGraph: (workspace: string) => getJson<WebTask>('/api/tasks/graph', {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ workspace }),
  }),
  proposeAnswer: (workspace: string, question: string, retrievalStrategy = 'auto') => getJson<WebTask>('/api/tasks/answer', {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ workspace, question, retrievalStrategy }),
  }),
  task: (id: string) => getJson<WebTask>(`/api/tasks/${encodeURIComponent(id)}`),
  taskEvents: (id: string) => getJson<TaskEvent[]>(`/api/tasks/${encodeURIComponent(id)}/events`),
  confirmTask: (id: string, token: string) => getJson<WebTask>(`/api/tasks/${encodeURIComponent(id)}/confirm`, {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ token }),
  }),
  resumeTask: (id: string) => getJson<WebTask>(`/api/tasks/${encodeURIComponent(id)}/resume`, { method: 'POST' }),
  cancelTask: (id: string) => getJson<WebTask>(`/api/tasks/${encodeURIComponent(id)}/cancel`, { method: 'POST' }),
  versions: (workspace: string) => getJson<GraphVersion[]>(`/api/workspaces/${encodeURIComponent(workspace)}/versions`),
  diffVersions: (workspace: string, left: string, right: string) => getJson<VersionDiff>(`/api/workspaces/${encodeURIComponent(workspace)}/versions/diff?left=${encodeURIComponent(left)}&right=${encodeURIComponent(right)}`),
  rollback: (workspace: string, version: string) => getJson<GraphVersion>(`/api/workspaces/${encodeURIComponent(workspace)}/versions/${encodeURIComponent(version)}/rollback`, { method: 'POST' }),
}
