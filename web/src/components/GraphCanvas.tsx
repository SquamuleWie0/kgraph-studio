import cytoscape from 'cytoscape'
import { useEffect, useRef, useState } from 'react'
import { Maximize2, ZoomIn, ZoomOut } from 'lucide-react'
import type { GraphEdge, GraphNode, GraphSnapshot } from '../types'

type Props = {
  graph?: GraphSnapshot
  query?: string
  selectedId?: string
  onSelect: (node?: GraphNode, edge?: GraphEdge) => void
}

export function GraphCanvas({ graph, query = '', selectedId, onSelect }: Props) {
  const root = useRef<HTMLDivElement>(null)
  const cyRef = useRef<cytoscape.Core | null>(null)
  const [compact, setCompact] = useState(false)

  useEffect(() => {
    const container = root.current
    if (!container) return
    const observer = new ResizeObserver(([entry]) => setCompact(entry.contentRect.width < 520))
    observer.observe(container)
    return () => observer.disconnect()
  }, [])

  useEffect(() => {
    if (!root.current || !graph) return
    const visibleNodes = compact
      ? graph.view === 'overview'
        ? [...graph.nodes.filter((node) => node.overviewCenter).slice(0, 4),
          ...graph.nodes.filter((node) => !node.overviewCenter).slice(0, 2)]
        : graph.nodes.slice(0, 6)
      : graph.nodes
    const visibleIds = new Set(visibleNodes.map((node) => node.id))
    const visibleEdges = graph.edges.filter((edge) => visibleIds.has(edge.source) && visibleIds.has(edge.target))
    const nodeMap = new Map(visibleNodes.map((node) => [node.id, node]))
    const needle = query.trim().toLocaleLowerCase()
    const matches = new Set(visibleNodes
      .filter((node) => needle && node.label.toLocaleLowerCase().includes(needle))
      .map((node) => node.id))
    const related = new Set<string>()
    if (matches.size) {
      for (const edge of visibleEdges) {
        if (matches.has(edge.source)) related.add(edge.target)
        if (matches.has(edge.target)) related.add(edge.source)
      }
    }
    const cy = cytoscape({
      container: root.current,
      elements: [
        ...visibleNodes.map((node) => ({
          data: { ...node },
          classes: [
            node.focus ? 'focus-node' : '',
            graph.view === 'overview' ? 'overview-node' : '',
            node.overviewCenter ? 'overview-center' : '',
            !needle ? '' : matches.has(node.id) ? 'search-match'
              : related.has(node.id) ? 'search-related' : 'search-dimmed',
          ].filter(Boolean).join(' '),
        })),
        ...visibleEdges.map((edge, index) => ({
          data: { id: `e-${index}`, source: edge.source, target: edge.target,
            weight: edge.weight, relation: edge.relation ?? '' },
          classes: [
            graph.nodes.some((node) => node.focus && (node.id === edge.source || node.id === edge.target))
              ? 'focus-relation' : '',
            !needle ? '' : matches.has(edge.source) || matches.has(edge.target)
              ? 'search-hit-edge' : 'search-dimmed-edge',
          ].filter(Boolean).join(' '),
        })),
      ],
      style: [
        {
          selector: 'node',
          style: {
            'background-color': '#28a58c',
            label: 'data(label)',
            color: '#eff8f6',
            'font-size': 20,
            'min-zoomed-font-size': 15,
            'font-weight': 600,
            'text-wrap': 'ellipsis',
            'text-max-width': '220px',
            'text-valign': 'bottom',
            'text-margin-y': 10,
            'text-background-color': '#142320',
            'text-background-opacity': 0.88,
            'text-background-padding': '3px',
            'text-background-shape': 'roundrectangle',
            width: 'mapData(degree, 1, 20, 44, 62)',
            height: 'mapData(degree, 1, 20, 44, 62)',
            'border-width': 2,
            'border-color': '#91dfcf',
          },
        },
        {
          selector: 'node.search-dimmed',
          style: { opacity: 0.16, 'text-opacity': 0.12 },
        },
        {
          selector: 'node.search-related',
          style: { opacity: 0.78, 'border-width': 2, 'border-color': '#82c6b7' },
        },
        {
          selector: 'node.search-match',
          style: {
            opacity: 1,
            width: 'mapData(degree, 1, 20, 50, 68)',
            height: 'mapData(degree, 1, 20, 50, 68)',
            'border-width': 4,
            'border-color': '#fff2b2',
            'overlay-color': '#fff2b2',
            'overlay-opacity': 0.16,
            'overlay-padding': 7,
            'z-index': 10,
          },
        },
        {
          selector: 'node.focus-node',
          style: {
            width: 126,
            height: 84,
            'background-color': '#f0c66e',
            'border-color': '#fff0c1',
            'border-width': 3,
            color: '#14221f',
            'font-size': 23,
            'min-zoomed-font-size': 16,
            'font-weight': 800,
            'text-max-width': '112px',
            'text-wrap': 'wrap',
            'text-valign': 'center',
            'text-halign': 'center',
            'text-background-opacity': 0,
            'z-index': 12,
          },
        },
        {
          selector: 'node.selected-node',
          style: {
            'border-width': 5,
            'border-color': '#ffdc70',
            'overlay-color': '#ffdc70',
            'overlay-opacity': 0.2,
            'overlay-padding': 9,
            'z-index': 14,
          },
        },
        {
          selector: 'node.overview-node',
          style: {
            'font-size': 20,
            'min-zoomed-font-size': 15,
            'text-max-width': '170px',
          },
        },
        {
          selector: 'node.overview-center',
          style: {
            'background-color': '#dd9c3a',
            'border-color': '#ffe29a',
            'border-width': 4,
            'font-size': 16,
            'font-weight': 800,
            'z-index': 8,
          },
        },
        {
          selector: 'edge',
          style: {
            width: 'mapData(weight, 1, 5, 1, 2.5)',
            'line-color': '#65837c',
            'target-arrow-color': '#65837c',
            'target-arrow-shape': 'triangle',
            'arrow-scale': 0.8,
            opacity: 0.72,
            'curve-style': 'bezier',
            label: '',
          },
        },
        { selector: 'edge.search-dimmed-edge', style: { opacity: 0.08 } },
        {
          selector: 'edge.selected-relation, edge.search-hit-edge, edge.focus-relation',
          style: {
            label: 'data(relation)',
            color: '#f3d894',
            'font-size': 14,
            'font-weight': 700,
            'text-wrap': 'wrap',
            'text-max-width': '190px',
            'text-rotation': 'autorotate',
            'text-background-color': '#13201e',
            'text-background-opacity': 0.9,
            'text-background-padding': '4px',
            'text-background-shape': 'roundrectangle',
            width: 3.5,
            'line-color': '#f0c66e',
            'target-arrow-color': '#f0c66e',
            opacity: 1,
            'z-index': 5,
          },
        },
        {
          selector: ':selected',
          style: {
            'border-width': 3,
            'border-color': '#f4f7f6',
            'background-color': '#e46f51',
          },
        },
      ],
      layout: graph.view === 'overview' ? {
        name: 'cose', animate: false, fit: true, padding: compact ? 42 : 90,
        randomize: true,
        nodeRepulsion: () => compact ? 16000 : 26000,
        idealEdgeLength: () => compact ? 150 : 210,
        nodeOverlap: 36,
        componentSpacing: compact ? 110 : 220,
      } : {
        name: 'concentric', animate: false, fit: true, padding: compact ? 48 : 80,
        minNodeSpacing: compact ? 64 : 128,
        concentric: (node) => node.data('focus') ? 10 : 1,
        levelWidth: () => 1,
      },
      minZoom: 0.3,
      maxZoom: 3,
    })
    cyRef.current = cy
    cy.on('tap', 'node', (event) => {
      cy.edges().removeClass('selected-relation')
      event.target.connectedEdges().addClass('selected-relation')
      cy.nodes().removeClass('selected-node')
      event.target.addClass('selected-node')
      const node = nodeMap.get(event.target.id())
      onSelect(node)
    })
    cy.on('tap', 'edge', (event) => {
      cy.edges().removeClass('selected-relation')
      event.target.addClass('selected-relation')
      const sourceId = event.target.source().id()
      const targetId = event.target.target().id()
      const source = nodeMap.get(sourceId)
      cy.nodes().removeClass('selected-node')
      cy.getElementById(source?.id ?? '').addClass('selected-node')
      onSelect(source, {
        source: sourceId,
        target: targetId,
        weight: Number(event.target.data('weight') ?? 1),
        relation: String(event.target.data('relation') ?? ''),
      })
    })
    cy.on('tap', (event) => {
      if (event.target === cy) {
        cy.edges().removeClass('selected-relation')
        onSelect(undefined)
        cy.nodes().removeClass('selected-node')
      }
    })
    return () => {
      cyRef.current = null
      cy.destroy()
    }
  }, [graph, query, compact, onSelect])

  useEffect(() => {
    const cy = cyRef.current
    if (!cy) return
    cy.nodes().removeClass('selected-node')
    if (selectedId) cy.getElementById(selectedId).addClass('selected-node')
  }, [graph, selectedId])

  const zoom = (delta: number) => {
    const cy = cyRef.current
    if (!cy) return
    cy.zoom({ level: Math.min(cy.maxZoom(), Math.max(cy.minZoom(), cy.zoom() + delta)),
      renderedPosition: { x: cy.width() / 2, y: cy.height() / 2 } })
  }

  return <div className="graph-canvas-frame">
    <div className="graph-canvas" ref={root} />
    <div className="graph-canvas-controls" role="toolbar" aria-label="图谱视图">
      <button type="button" title="放大" aria-label="放大图谱" onClick={() => zoom(0.2)}><ZoomIn size={19} /></button>
      <button type="button" title="缩小" aria-label="缩小图谱" onClick={() => zoom(-0.2)}><ZoomOut size={19} /></button>
      <button type="button" title="适配视图" aria-label="适配整个图谱" onClick={() => cyRef.current?.fit(undefined, compact ? 48 : 90)}><Maximize2 size={18} /></button>
    </div>
  </div>
}
