import { BadRequestException } from '@nestjs/common';
import { parseAiResultBody } from './ai-result';

const SEGMENT = {
  index: 0,
  startSec: 0,
  endSec: 3,
  probs: { original: 0.1, time_stretch: 0.9, pitch_shift: 0.1, resample: 0.2 },
};
const COMPLETED = {
  metadataId: '5b0c1a64-6f6e-4a53-9c43-2f0d1a2b3c4d',
  status: 'completed',
  score: 0.82,
  isManipulated: true,
  label: 'time_stretch',
  segments: [SEGMENT],
  modelVersion: 'mixauditor-v3.pt@2026-12-23T13:56:05+00:00',
};

function problemsOf(body: unknown): string[] {
  try {
    parseAiResultBody(body);
  } catch (error) {
    const response = (error as BadRequestException).getResponse();
    return (response as { message: string[] }).message;
  }
  return [];
}

describe('parseAiResultBody', () => {
  it('accepts a result and a failure', () => {
    const { metadataId } = COMPLETED;
    const failed = { metadataId, status: 'failed', error: 'No weights.' };

    expect(parseAiResultBody(COMPLETED)).toEqual(COMPLETED);
    expect(parseAiResultBody(failed)).toEqual(failed);
  });

  it('lists every problem at once', () => {
    expect(
      problemsOf({ metadataId: 'abc', status: 'completed', score: 1.5 }),
    ).toHaveLength(6);
  });

  it.each([
    [null, 'The body must be a JSON object.'],
    [{ ...COMPLETED, status: 'done' }, "status must be 'completed'"],
    [{ ...COMPLETED, label: 'chorus' }, 'label must be one of'],
    [
      { ...COMPLETED, segments: Array<unknown>(21).fill(SEGMENT) },
      'segments must be a list of at most 20.',
    ],
    [
      { ...COMPLETED, segments: [{ ...SEGMENT, endSec: -1 }] },
      'segments[0].endSec',
    ],
    [
      { ...COMPLETED, segments: [{ ...SEGMENT, probs: { original: 2 } }] },
      'segments[0].probs.original',
    ],
  ])('refuses %j', (body, problem) => {
    expect(problemsOf(body).join(' ')).toContain(problem);
  });
});
