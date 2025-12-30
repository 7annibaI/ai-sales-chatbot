export type Confidence = "HIGH" | "MEDIUM" | "LOW";

export type ChatSource = {
  title: string;
  source_name: string;
  url?: string | null;
  page_or_time?: string | null;
  excerpt: string;
};

export type ChatResponse = {
  answer_ar: string;
  sources: ChatSource[];
  confidence: Confidence;
  disclaimer: string;
  refusal_reason?: string | null;
};

