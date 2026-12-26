import {
  Fields,
  isObject,
  isProbability,
  refuse,
  UUID,
} from '../common/validation';

const AI_LABELS = [
  'original',
  'time_stretch',
  'pitch_shift',
  'resample',
] as const;
export type AiLabel = (typeof AI_LABELS)[number];

/** Must match MAX_SEGMENTS in AI/ai-worker/detector.py. */
const MAX_SEGMENTS = 20;

/** One analysed 3-second fragment and the model's probability for each class. */
export interface AiSegment {
  index: number;
  startSec: number;
  endSec: number;
  probs: Record<AiLabel, number>;
}

/** Body the AI worker posts to /audio/webhook/ai-result. */
export type AiResultBody =
  | {
      metadataId: string;
      status: 'completed';
      score: number;
      isManipulated: boolean;
      label: AiLabel;
      segments: AiSegment[];
      modelVersion: string;
    }
  | { metadataId: string; status: 'failed'; error: string };

function segmentProblems(segment: unknown, at: string): string[] {
  if (!isObject(segment)) return [`${at} must be an object.`];
  const problems: string[] = [];
  for (const name of ['index', 'startSec', 'endSec']) {
    const value = segment[name];
    if (typeof value !== 'number' || value < 0) {
      problems.push(`${at}.${name} must be a number from 0.`);
    }
  }
  const { probs } = segment;
  if (!isObject(probs)) {
    return [...problems, `${at}.probs must be an object.`];
  }
  for (const label of AI_LABELS) {
    if (!isProbability(probs[label])) {
      problems.push(`${at}.probs.${label} must be a number from 0 to 1.`);
    }
  }
  return problems;
}

function completedProblems(body: Fields): string[] {
  const problems: string[] = [];
  if (!isProbability(body.score)) {
    problems.push('score must be a number from 0 to 1.');
  }
  if (typeof body.isManipulated !== 'boolean') {
    problems.push('isManipulated must be true or false.');
  }
  if (!AI_LABELS.includes(body.label as AiLabel)) {
    problems.push(`label must be one of ${AI_LABELS.join(', ')}.`);
  }
  if (typeof body.modelVersion !== 'string') {
    problems.push('modelVersion must be a string.');
  }
  if (!Array.isArray(body.segments) || body.segments.length > MAX_SEGMENTS) {
    problems.push(`segments must be a list of at most ${MAX_SEGMENTS}.`);
    return problems;
  }
  body.segments.forEach((segment, i) =>
    problems.push(...segmentProblems(segment, `segments[${i}]`)),
  );
  return problems;
}

/** Validates the webhook body. Throws 400 with every problem found. */
export function parseAiResultBody(body: unknown): AiResultBody {
  if (!isObject(body)) {
    refuse(['The body must be a JSON object.']);
  }
  const fields = body as Fields;
  const problems: string[] = [];
  if (typeof fields.metadataId !== 'string' || !UUID.test(fields.metadataId)) {
    problems.push('metadataId must be a UUID.');
  }
  if (fields.status === 'completed') {
    problems.push(...completedProblems(fields));
  } else if (fields.status !== 'failed') {
    problems.push("status must be 'completed' or 'failed'.");
  } else if (typeof fields.error !== 'string') {
    problems.push('error must be a string.');
  }
  refuse(problems);
  return body as AiResultBody;
}
