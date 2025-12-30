const API_URL = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000';

export async function chatWithBot(message: string, sessionId?: string) {
  const res = await fetch(`${API_URL}/chat/`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ message, session_id: sessionId }),
  });
  if (!res.ok) throw new Error('Network response was not ok');
  return res.json();
}

export async function sendFeedback(sessionId: string, message: string, rating: 'up' | 'down', note?: string) {
  const res = await fetch(`${API_URL}/feedback/`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ session_id: sessionId, message, rating, note }),
  });
  return res.json();
}
