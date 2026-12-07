import { lazy, Suspense, useEffect, useState } from 'react'
import { Activity, DatabaseZap, GitBranch, Radio, Search, ShieldCheck } from 'lucide-react'
import { NavLink, Navigate, Route, Routes } from 'react-router-dom'
import { api } from './api'

const GraphBuilder = lazy(() => import('./pages/GraphBuilder').then((module) => ({ default: module.GraphBuilder })))
const RagConsole = lazy(() => import('./pages/RagConsole').then((module) => ({ default: module.RagConsole })))

function AppShell() {
  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand-block">
          <div className="brand-mark"><GitBranch size={19} /></div>
          <div>
            <strong>知识图谱与智能问答平台</strong>
            <span>资料管理、知识关联与智能检索</span>
          </div>
        </div>
        <nav className="system-switch" aria-label="系统切换">
          <NavLink to="/builder"><DatabaseZap size={16} />知识图谱管理</NavLink>
          <NavLink to="/rag"><Search size={16} />智能问答</NavLink>
        </nav>
        <div className="safety-state" title="免费模型任务自动开始；其他在线模型需要先确认费用">
          <ShieldCheck size={15} />免费任务自动运行
        </div>
      </header>
      <main className="app-main">
        <Suspense fallback={<div className="page-loading">正在装载系统模块</div>}>
          <Routes>
            <Route path="/builder" element={<GraphBuilder />} />
            <Route path="/rag" element={<RagConsole />} />
            <Route path="*" element={<Navigate to="/builder" replace />} />
          </Routes>
        </Suspense>
      </main>
      <footer className="statusbar">
        <span><Radio size={13} />本地服务</span>
        <span><Activity size={13} />真实资料与运行记录</span>
        <span>免费模型自动运行 · 其他在线模型先确认费用</span>
      </footer>
    </div>
  )
}

function LoginGate() {
  const [ready, setReady] = useState(false)
  const [authenticated, setAuthenticated] = useState(false)
  const [username, setUsername] = useState('')
  const [password, setPassword] = useState('')
  const [error, setError] = useState('')

  useEffect(() => {
    api.authMe().then((result) => { setAuthenticated(result.authenticated); setReady(true) }).catch(() => setReady(true))
  }, [])

  if (!ready) return <div className="page-loading">正在检查登录状态</div>
  if (authenticated) return <AppShell />
  return <main className="login-page"><form className="login-panel" onSubmit={async (event) => {
    event.preventDefault(); setError('')
    try { await api.login(username, password); setAuthenticated(true) }
    catch (reason) { setError(reason instanceof Error ? reason.message : '登录失败') }
  }}><h1>KGraph Studio</h1><p>登录后管理你的资料库和知识图谱</p>
    <label>用户名<input autoComplete="username" value={username} onChange={(event) => setUsername(event.target.value)} /></label>
    <label>密码<input type="password" autoComplete="current-password" value={password} onChange={(event) => setPassword(event.target.value)} /></label>
    {error && <div className="inline-error">{error}</div>}
    <button className="primary-action" disabled={!username || !password}>登录</button>
  </form></main>
}

export default function App() {
  return <LoginGate />
}
