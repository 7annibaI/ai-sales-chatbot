FROM node:20-alpine

WORKDIR /app

# Copy package files
COPY apps/web/package*.json ./
RUN npm ci

# Copy application code
COPY apps/web/ ./
COPY packages/shared/ ../packages/shared/

RUN npm run build

EXPOSE 3000

CMD ["npm", "run", "start"]
