'use client'

import { useState } from 'react'

interface Source {
  title: string
  source_name: string
  url?: string
  page_or_time?: string
  excerpt: string
}

interface SourceListProps {
  sources: Source[]
  showExcerpts: boolean
}

export default function SourceList({ sources, showExcerpts }: SourceListProps) {
  const [expanded, setExpanded] = useState(false)

  if (sources.length === 0) return null

  return (
    <div className="mt-2 border-t border-gray-200 pt-2">
      <button
        onClick={() => setExpanded(!expanded)}
        className="text-sm text-blue-600 hover:text-blue-800 flex items-center gap-2"
      >
        <span>{expanded ? '▼' : '▶'}</span>
        <span>عرض المصادر ({sources.length})</span>
      </button>
      
      {expanded && (
        <div className="mt-2 space-y-2">
          {sources.map((source, index) => (
            <div
              key={index}
              className="bg-blue-50 border border-blue-200 rounded p-3 text-sm"
            >
              <div className="font-semibold text-gray-800">{source.title}</div>
              <div className="text-gray-600 mt-1">
                <span className="font-medium">المصدر:</span> {source.source_name}
                {source.page_or_time && (
                  <span className="mr-2">
                    {' • '}
                    <span className="font-medium">الصفحة/الوقت:</span> {source.page_or_time}
                  </span>
                )}
              </div>
              {source.url && (
                <a
                  href={source.url}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="text-blue-600 hover:underline mt-1 block"
                >
                  رابط المصدر →
                </a>
              )}
              {showExcerpts && (
                <div className="mt-2 pt-2 border-t border-blue-200">
                  <div className="text-xs text-gray-500 mb-1">مقتطف:</div>
                  <div className="text-gray-700 italic">{source.excerpt}</div>
                </div>
              )}
            </div>
          ))}
        </div>
      )}
    </div>
  )
}
