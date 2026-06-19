# Grandmaster Chess AI Coach

A React + Express chess coaching app with local Stockfish-style analysis and Gemini-powered explanations.

## Setup

```bash
npm install
cp .env.example .env
# add GEMINI_API_KEY to .env
npm run dev
```

## Production

```bash
npm run build
npm start
```

## Health Check

```bash
curl http://localhost:3000/api/health
```
