import { BadRequestException } from '@nestjs/common';

export const UUID =
  /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;

export type Fields = Record<string, unknown>;

export function isObject(value: unknown): value is Fields {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

/** A number from 0 to 1. */
export function isProbability(value: unknown): value is number {
  return typeof value === 'number' && value >= 0 && value <= 1;
}

/** Answers 400 with the whole list, so that a client can fix everything at once. */
export function refuse(problems: string[]): void {
  if (problems.length > 0) {
    throw new BadRequestException(problems);
  }
}
