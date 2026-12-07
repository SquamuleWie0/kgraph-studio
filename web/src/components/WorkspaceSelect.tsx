import { ChevronDown } from 'lucide-react'
import type { Workspace } from '../types'

type Props = {
  items: Workspace[]
  value: string
  onChange: (value: string) => void
}

export function WorkspaceSelect({ items, value, onChange }: Props) {
  return (
    <label className="select-wrap">
      <span>资料库</span>
      <select value={value} onChange={(event) => onChange(event.target.value)}>
        {items.map((item) => (
          <option key={item.id} value={item.id}>
            {item.source === 'user' ? '我的资料 · ' : '示例数据 · '}{item.label}
          </option>
        ))}
      </select>
      <ChevronDown size={15} />
    </label>
  )
}
