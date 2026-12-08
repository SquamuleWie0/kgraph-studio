export type Workspace = {
  id: string
  label: string
  source: 'benchmark' | 'user'
  questions: number
  paragraphs: number
  chunks: number
  hasDense: boolean
  hasBm25: boolean
  hasGraph: boolean
  graphStale?: boolean
  graphSizeMb: number
  extractedChunks: number
  updatedAt: number | null
}

export type UploadDocument = {
  name: string
  text: string
}

export type GraphNode = {
  id: string
  label: string
  type: 'paragraph' | 'entity'
  degree: number
  focus?: boolean
  overviewCenter?: boolean
  sourcePids?: string[]
}

export type GraphEdge = {
  source: string
  target: string
  weight: number
  relation?: string
}

export type GraphSnapshot = {
  nodes: GraphNode[]
  edges: GraphEdge[]
  matches: Array<{ id: string; label: string; degree: number }>
  query: string
  matched: number
  overviewOffset?: number
  overviewLimit?: number
  overviewTotal?: number
  view?: 'overview' | 'ego' | 'suggestions'
  edgeSource?: 'triples' | 'entity_adjacency'
  totalNodes: number
  totalEdges: number
}

export type GraphReview = {
  items: Array<{ subject: string; relation: string; object: string; chunkIds: string[]; pids: string[]; supportCount: number; confidence: number }>
  conflicts: Array<{ subject: string; relation: string; objects: string[]; severity: string }>
  count: number
  query: string
}

export type GraphProvenance = {
  pid: string
  title: string
  source?: string
  sentences: string[]
}

export type SearchResult = {
  rank: number
  chunkId: string
  pid: string
  title: string
  source?: string
  text: string
  offset: number
  matchedTerms?: string[]
  lexicalScore?: number
  graphScore?: number
}

export type LibraryDocument = {
  pid: string
  title: string
  source?: string
  text: string
}

export type SearchResponse = {
  workspace: string
  strategy: string
  query: string
  latencyMs: number
  results: SearchResult[]
  remoteCalls: number
  note: string
}

export type LibraryDocumentsResponse = {
  items: LibraryDocument[]
  count: number
  query: string
}

export type RunSummary = {
  id: string
  workspace: string
  config: string
  planner: string
  reader: string
  state: string
  completed: number
  retrieved: number
  scored: number
  total: number
  progress: number
  startedAt?: number
  updatedAt?: number
  lastEvent: string
  log: string
}

export type CostRange = { low: number; high: number }

export type TaskEvent = {
  ts: number
  event: string
  message?: string
  progress?: number
  completed?: number
  total?: number
  [key: string]: unknown
}

export type Usage = {
  calls?: number
  failed?: number
  inputTokens?: number | null
  outputTokens?: number | null
  reportedInputTokens?: number
  reportedOutputTokens?: number
  tokenUsageCalls?: number
  tokenUsageStatus?: string
  actualCostUsd?: number | null
  reportedCostUsd?: number
  costUsageCalls?: number
  costUsageStatus?: string
  measurementSource?: string
  batchIds?: string[]
}

export type AnswerResult = {
  answer: string
  answerOrigin?: 'model' | 'reader_cache'
  quotes: string[]
  citations: Array<{ number: number; pid: string; title: string; source?: string; text: string; chunkIds: string[] }>
  plannerTrace: Array<Record<string, unknown>>
  graphRetrieval?: {
    requestedStrategy: string
    strategy: string
    enabled: boolean
    graphVersion?: string | null
    fallbackReason?: string | null
    rounds: Array<{ round: number; textPids: string[]; graphCandidatePids: string[]; graphAddedPids: string[] }>
  }
  citationAudit?: { matched: number; unmatched: string[]; valid: boolean }
  usage: { planner: Usage; reader: Usage }
}

export type WebTask = {
  id: string
  kind: 'build_graph' | 'answer'
  state: 'proposed' | 'queued' | 'running' | 'completed' | 'failed' | 'interrupted'
  payload: { workspace: string; question?: string }
  estimate: Record<string, unknown> & { estimatedCostUsd?: CostRange | null }
  confirmationToken?: string
  progress: number
  createdAt: number
  updatedAt: number
  usage?: Usage
  error?: string
  result?: AnswerResult | Record<string, unknown>
}

export type GraphVersion = {
  id: string
  createdAt: number
  graphSha256: string
  model: string
  active: boolean
  stats?: Record<string, unknown>
  usage?: Usage
}

export type VersionDiff = {
  left: string
  right: string
  nodesAdded: number
  nodesRemoved: number
  edgesAdded: number
  edgesRemoved: number
}
