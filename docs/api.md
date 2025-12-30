## API Contract

### Public

- `POST /chat` `{ message, session_id? }` -> `{ answer_ar, sources[], confidence, disclaimer, refusal_reason? }`
- `POST /feedback` `{ session_id, message, rating, note? }` -> `{ status }`

### Admin (JWT)

- `POST /admin/login` `{ email, password }` -> `{ token }`
- `POST /admin/upload` (multipart `file`) -> `{ job_id }`
- `POST /admin/reindex` -> `{ status }`
- `GET /admin/fatwas` -> list
- `GET /admin/fatwas/{id}` -> fatwa + chunks
- `GET /admin/failures` -> list

