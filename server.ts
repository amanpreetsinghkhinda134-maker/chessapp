import express from 'express';
import path from 'path';
import { fileURLToPath } from 'url';
import { createServer as createViteServer } from 'vite';
import { GoogleGenAI, Type } from '@google/genai';
import dotenv from 'dotenv';

dotenv.config();

const app = express();
app.use(express.json({ limit: '1mb' }));

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const PORT = Number(process.env.PORT || 3000);
const GEMINI_MODEL = process.env.GEMINI_MODEL || 'gemini-2.5-flash';

let aiClient: GoogleGenAI | null = null;

function getGeminiClient(): GoogleGenAI | null {
  const apiKey = process.env.GEMINI_API_KEY;

  if (!apiKey || apiKey === 'MY_GEMINI_API_KEY' || apiKey.trim() === '') {
    return null;
  }

  if (!aiClient) {
    aiClient = new GoogleGenAI({
      apiKey,
      httpOptions: {
        headers: {
          'User-Agent': 'grandmaster-chess-ai-coach',
        },
      },
    });
  }

  return aiClient;
}

const sleep = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));

type GeminiGenerateRequest = Parameters<GoogleGenAI['models']['generateContent']>[0];

function getErrorStatus(error: any): number | undefined {
  const rawStatus = error?.status || error?.code || error?.response?.status;
  const numericStatus = Number(rawStatus);
  return Number.isFinite(numericStatus) ? numericStatus : undefined;
}

function isRetryableGeminiError(error: any): boolean {
  const status = getErrorStatus(error);
  const message = String(error?.message || error || '').toLowerCase();

  return (
    status === 429 ||
    status === 500 ||
    status === 502 ||
    status === 503 ||
    status === 504 ||
    message.includes('unavailable') ||
    message.includes('high demand') ||
    message.includes('rate limit') ||
    message.includes('temporarily')
  );
}

function safeParseJson(text: string) {
  try {
    return JSON.parse(text);
  } catch {
    const start = text.indexOf('{');
    const end = text.lastIndexOf('}');
    if (start >= 0 && end > start) {
      return JSON.parse(text.slice(start, end + 1));
    }
    throw new Error('Gemini returned invalid JSON.');
  }
}

async function generateGeminiJson<T>(
  ai: GoogleGenAI,
  request: GeminiGenerateRequest,
  retries = 2
): Promise<T> {
  let lastError: any;

  for (let attempt = 0; attempt <= retries; attempt += 1) {
    try {
      const response = await ai.models.generateContent(request);
      return safeParseJson(response.text || '{}') as T;
    } catch (error: any) {
      lastError = error;

      if (!isRetryableGeminiError(error) || attempt === retries) {
        throw error;
      }

      await sleep(700 * Math.pow(2, attempt));
    }
  }

  throw lastError;
}

type CoachData = {
  moveQuality: 'book' | 'best' | 'excellent' | 'good' | 'inaccuracy' | 'mistake' | 'blunder';
  qualityLabel: string;
  shortSummary: string;
  moveDescription: string;
  positionalIdeas: string[];
  tacticalThreats: string[];
  whitePlan: string;
  blackPlan: string;
  recommendedContinuations: Array<{ line: string; description: string }>;
  generalMaxim: string;
};

type RepertoireData = {
  soundnessRating: string;
  theoreticalSoundness: string;
  tacticalTraps: string[];
  typicalPlans: { white: string; black: string };
  alternatives: Array<{
    moveNum: number;
    playedMove: string;
    suggestedAlternative: string;
    reason: string;
  }>;
  generalNotes: string;
};

type PuzzleData = {
  tacticalMotif: string;
  detailedCalculations: string[];
  positionalImbalances: string;
  advice: string;
};

function formatEngineEval(evaluation: any, bestMove?: string): string {
  if (!evaluation) {
    return 'Local engine analysis is not available for this position yet.';
  }

  const score = evaluation.type === 'mate'
    ? `mate score ${evaluation.value}`
    : `${evaluation.value > 0 ? '+' : ''}${(Number(evaluation.value || 0) / 100).toFixed(2)} pawns`;

  return `Local engine view: ${score}. Best move hint or PV: ${bestMove || 'not available'}.`;
}

function demoCoachData(move?: string | null, bestMove?: string | null): CoachData {
  return {
    moveQuality: bestMove ? 'good' : 'excellent',
    qualityLabel: 'Reliable Positional Guidance',
    shortSummary: `${move || 'This position'} keeps the game strategically rich while preserving central coordination.`,
    moveDescription: 'The position should be approached through piece activity, king safety, and pawn-break timing. Prioritize improving your least active piece before committing to irreversible pawn moves. The side with better coordination should look for open files and tactical pressure rather than chasing material immediately.',
    positionalIdeas: [
      'Improve minor pieces toward central outposts and open diagonals.',
      'Use rook activity on open or half-open files before launching a direct attack.',
      'Avoid weakening the king shelter unless the resulting initiative is concrete.'
    ],
    tacticalThreats: [
      'Check candidate forcing moves first: checks, captures, and direct threats.',
      'Watch for pins against the king or queen on open files and diagonals.',
      'Look for knight forks if heavy pieces become loose or undefended.'
    ],
    whitePlan: 'White should coordinate the pieces around central control and seek a useful pawn break only after development is complete. If the position opens, rooks should quickly occupy the most active file.',
    blackPlan: 'Black should challenge the center before White consolidates a space advantage. Counterplay should target loose pieces and vulnerable light or dark squares around the king.',
    recommendedContinuations: [
      {
        line: bestMove || 'Improve the worst-placed piece, then contest the center',
        description: 'This keeps the plan practical while waiting for exact engine-backed AI commentary.'
      }
    ],
    generalMaxim: 'When there is no tactic, improve your worst-placed piece.'
  };
}

function demoRepertoireData(name?: string, moves: string[] = []): RepertoireData {
  return {
    soundnessRating: 'Practically Sound',
    theoreticalSoundness: `${name || 'This repertoire'} follows healthy opening principles when it develops pieces, contests the center, and preserves king safety. The line should be checked for move-order traps, especially if one side delays castling or moves the same piece repeatedly. As a training line, it is useful if each move has a clear strategic purpose rather than only memorized theory.`,
    tacticalTraps: [
      'Delayed development can allow central breaks with tempo.',
      'Loose back-rank pieces may invite forks on c2, c7, f2, or f7.',
      'Early pawn expansion can leave backward pawns or weak squares behind.'
    ],
    typicalPlans: {
      white: 'White usually aims for central space, rapid castling, and pressure on open files. If Black concedes the center, White should convert space into piece activity rather than overextending pawns.',
      black: 'Black should challenge the center with timely pawn breaks and avoid passive development. Counterplay often comes from undermining White’s pawn chain or trading active attacking pieces.'
    },
    alternatives: [
      {
        moveNum: Math.max(1, moves.length),
        playedMove: moves[moves.length - 1] || 'current move',
        suggestedAlternative: 'Nf3 / Nf6',
        reason: 'Developing a knight toward the center is normally flexible, supports castling, and keeps several pawn-structure choices available.'
      }
    ],
    generalNotes: 'A strong repertoire is not just a move list; it is a collection of repeatable plans.'
  };
}

function demoPuzzleData(moves: string[] = [], theme?: string, difficulty?: string): PuzzleData {
  return {
    tacticalMotif: `${theme || 'Forcing Sequence'} Pattern`,
    detailedCalculations: moves.map((move, index) => `${index + 1}. ${move} — This move should be calculated as part of the forcing chain, checking whether the opponent has a defensive resource after every check, capture, or threat.`),
    positionalImbalances: `This ${difficulty || 'training'} puzzle is built around forcing moves, vulnerable king geometry, and overloaded defenders. The winning method is to reduce the opponent’s choices until the tactic becomes unavoidable.`,
    advice: 'Calculate checks first, then captures, then threats; never stop before checking the opponent’s best defensive reply.'
  };
}

function geminiUnavailableResponse(res: express.Response, data: unknown, warning: string) {
  return res.json({ warning, fallback: true, data });
}

app.get('/api/health', (_req, res) => {
  res.json({
    ok: true,
    geminiConfigured: Boolean(getGeminiClient()),
    model: GEMINI_MODEL,
  });
});

app.post('/api/chess/analyze', async (req, res): Promise<any> => {
  try {
    const { fen, move, history = [], color, evaluation, bestMove } = req.body || {};

    if (!fen || typeof fen !== 'string') {
      return res.status(400).json({ error: 'Missing FEN parameter.' });
    }

    const ai = getGeminiClient();
    if (!ai) {
      return geminiUnavailableResponse(
        res,
        demoCoachData(move, bestMove),
        'Gemini API key is not configured. Showing built-in coaching guidance.'
      );
    }

    const historyText = Array.isArray(history) && history.length > 0
      ? `Full move list so far: ${history.join(', ')}`
      : 'This is the first analyzed position or a custom setup.';

    const systemInstruction = `You are an elite International Grandmaster and world-class chess mentor. Explain chess positions with practical clarity. Evaluate the last move as one of: book, best, excellent, good, inaccuracy, mistake, blunder. Discuss pawn structure, weak squares, king safety, piece activity, tactical threats, and plans for both sides. Return only strict JSON matching the schema.`;

    const prompt = `
FEN: ${fen}
Side to move: ${color === 'b' ? 'Black' : 'White'}
Last move played: ${move || 'None'}
${historyText}
${formatEngineEval(evaluation, bestMove)}

Give a detailed but clean grandmaster explanation for the current position.
`;

    const parsedData = await generateGeminiJson<CoachData>(ai, {
      model: GEMINI_MODEL,
      contents: prompt,
      config: {
        systemInstruction,
        temperature: 0.15,
        responseMimeType: 'application/json',
        responseSchema: {
          type: Type.OBJECT,
          properties: {
            moveQuality: { type: Type.STRING },
            qualityLabel: { type: Type.STRING },
            shortSummary: { type: Type.STRING },
            moveDescription: { type: Type.STRING },
            positionalIdeas: { type: Type.ARRAY, items: { type: Type.STRING } },
            tacticalThreats: { type: Type.ARRAY, items: { type: Type.STRING } },
            whitePlan: { type: Type.STRING },
            blackPlan: { type: Type.STRING },
            recommendedContinuations: {
              type: Type.ARRAY,
              items: {
                type: Type.OBJECT,
                properties: {
                  line: { type: Type.STRING },
                  description: { type: Type.STRING },
                },
                required: ['line', 'description'],
              },
            },
            generalMaxim: { type: Type.STRING },
          },
          required: ['moveQuality', 'qualityLabel', 'shortSummary', 'moveDescription', 'positionalIdeas', 'tacticalThreats', 'whitePlan', 'blackPlan', 'recommendedContinuations', 'generalMaxim'],
        },
      },
    });

    return res.json({ data: parsedData });
  } catch (error: any) {
    console.error('Gemini Analysis API Error:', error);

    if (isRetryableGeminiError(error)) {
      return geminiUnavailableResponse(
        res,
        demoCoachData(req.body?.move, req.body?.bestMove),
        'The AI coach is temporarily busy. Showing reliable fallback coaching guidance.'
      );
    }

    return res.status(500).json({
      error: 'Failed to analyze move via Gemini.',
      details: process.env.NODE_ENV === 'production' ? 'Internal Gemini analysis error.' : error.message || String(error),
    });
  }
});

app.post('/api/chess/repertoire-analyze', async (req, res): Promise<any> => {
  try {
    const { name, side, moves, fen } = req.body || {};

    if (!Array.isArray(moves) || moves.length === 0) {
      return res.status(400).json({ error: 'Missing moves history for repertoire.' });
    }

    const ai = getGeminiClient();
    if (!ai) {
      return geminiUnavailableResponse(res, demoRepertoireData(name, moves), 'Gemini API key is not configured. Showing built-in opening guidance.');
    }

    const systemInstruction = `You are an elite International Grandmaster opening theorist. Evaluate custom chess repertoires for theoretical soundness, tactical traps, typical plans, alternatives, and study value. Return only strict JSON matching the schema.`;

    const prompt = `
Repertoire name: ${name || 'Unnamed Line'}
Side practiced: ${side === 'b' ? 'Black' : 'White'}
Move sequence: ${moves.join(' -> ')}
Final FEN: ${fen || 'not provided'}

Evaluate this repertoire like a professional opening coach.
`;

    const parsedData = await generateGeminiJson<RepertoireData>(ai, {
      model: GEMINI_MODEL,
      contents: prompt,
      config: {
        systemInstruction,
        temperature: 0.2,
        responseMimeType: 'application/json',
        responseSchema: {
          type: Type.OBJECT,
          properties: {
            soundnessRating: { type: Type.STRING },
            theoreticalSoundness: { type: Type.STRING },
            tacticalTraps: { type: Type.ARRAY, items: { type: Type.STRING } },
            typicalPlans: {
              type: Type.OBJECT,
              properties: {
                white: { type: Type.STRING },
                black: { type: Type.STRING },
              },
              required: ['white', 'black'],
            },
            alternatives: {
              type: Type.ARRAY,
              items: {
                type: Type.OBJECT,
                properties: {
                  moveNum: { type: Type.INTEGER },
                  playedMove: { type: Type.STRING },
                  suggestedAlternative: { type: Type.STRING },
                  reason: { type: Type.STRING },
                },
                required: ['moveNum', 'playedMove', 'suggestedAlternative', 'reason'],
              },
            },
            generalNotes: { type: Type.STRING },
          },
          required: ['soundnessRating', 'theoreticalSoundness', 'tacticalTraps', 'typicalPlans', 'alternatives', 'generalNotes'],
        },
      },
    });

    return res.json({ data: parsedData });
  } catch (error: any) {
    console.error('Gemini Repertoire API Error:', error);

    if (isRetryableGeminiError(error)) {
      return geminiUnavailableResponse(res, demoRepertoireData(req.body?.name, req.body?.moves), 'The AI opening coach is temporarily busy. Showing fallback repertoire guidance.');
    }

    return res.status(500).json({
      error: 'Failed to analyze opening repertoire.',
      details: process.env.NODE_ENV === 'production' ? 'Internal Gemini repertoire error.' : error.message || String(error),
    });
  }
});

app.post('/api/chess/puzzle-explain', async (req, res): Promise<any> => {
  try {
    const { fen, moves, theme, difficulty } = req.body || {};

    if (!fen || !Array.isArray(moves) || moves.length === 0) {
      return res.status(400).json({ error: 'Missing core puzzle parameters.' });
    }

    const ai = getGeminiClient();
    if (!ai) {
      return geminiUnavailableResponse(res, demoPuzzleData(moves, theme, difficulty), 'Gemini API key is not configured. Showing built-in puzzle guidance.');
    }

    const systemInstruction = `You are a legendary chess tactician and puzzle coach. Explain tactical puzzle solutions move by move with exact calculation logic, positional causes, and practical solving advice. Return only strict JSON matching the schema.`;

    const prompt = `
Starting FEN: ${fen}
Solution moves: ${moves.join(', ')}
Theme: ${theme || 'General tactic'}
Difficulty: ${difficulty || 'Intermediate'}

Explain why the solution works and how to calculate it.
`;

    const parsedData = await generateGeminiJson<PuzzleData>(ai, {
      model: GEMINI_MODEL,
      contents: prompt,
      config: {
        systemInstruction,
        temperature: 0.15,
        responseMimeType: 'application/json',
        responseSchema: {
          type: Type.OBJECT,
          properties: {
            tacticalMotif: { type: Type.STRING },
            detailedCalculations: { type: Type.ARRAY, items: { type: Type.STRING } },
            positionalImbalances: { type: Type.STRING },
            advice: { type: Type.STRING },
          },
          required: ['tacticalMotif', 'detailedCalculations', 'positionalImbalances', 'advice'],
        },
      },
    });

    return res.json({ data: parsedData });
  } catch (error: any) {
    console.error('Gemini Puzzle API Error:', error);

    if (isRetryableGeminiError(error)) {
      return geminiUnavailableResponse(res, demoPuzzleData(req.body?.moves, req.body?.theme, req.body?.difficulty), 'The AI puzzle coach is temporarily busy. Showing fallback tactical guidance.');
    }

    return res.status(500).json({
      error: 'Failed to explain tactical puzzle sequence.',
      details: process.env.NODE_ENV === 'production' ? 'Internal Gemini puzzle error.' : error.message || String(error),
    });
  }
});

async function bootstrapServer() {
  if (process.env.NODE_ENV !== 'production') {
    const viteInstance = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(viteInstance.middlewares);
  } else {
    const distFolder = path.join(__dirname, 'dist');
    app.use(express.static(distFolder));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distFolder, 'index.html'));
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`[Chess Coach Backend] Server running on http://0.0.0.0:${PORT}`);
  });
}

bootstrapServer().catch((err) => {
  console.error('[Chess Coach Backend] Fatal initialization error:', err);
  process.exitCode = 1;
});
