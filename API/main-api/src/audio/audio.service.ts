import { InjectQueue } from '@nestjs/bull';
import { Injectable, Logger } from '@nestjs/common';
import { InjectRepository } from '@nestjs/typeorm';
import type { Queue } from 'bull';
import { mkdir, writeFile } from 'fs/promises';
import * as path from 'path';
import { Repository } from 'typeorm';
import { sha256Hex } from '../blockchain/file-hash';
import { SongsService } from '../songs/songs.service';
import type { AiResultBody } from './ai-result';
import { AudioMetadata } from './audio.entity';
import { toVerificationResponse } from './verification.dto';
import type {
  VerificationListResponse,
  VerificationResponse,
} from './verification.dto';

export const AUDIO_QUEUE = 'audio-analysis';

@Injectable()
export class AudioService {
  private readonly logger = new Logger(AudioService.name);
  /** Shared with the worker, which reads the files by their paths. */
  private readonly folder = path.join(process.cwd(), 'storage', 'uploads');

  constructor(
    @InjectRepository(AudioMetadata)
    private readonly audioRepository: Repository<AudioMetadata>,
    @InjectQueue(AUDIO_QUEUE)
    private readonly audioQueue: Queue,
    private readonly songsService: SongsService,
  ) {}

  /** Looks the file up in the registry and asks the AI worker to listen to it. */
  async processNewFile(
    file: Express.Multer.File,
  ): Promise<VerificationResponse> {
    await mkdir(this.folder, { recursive: true });
    const storagePath = path.join(
      this.folder,
      `${Date.now()}-${file.originalname}`,
    );
    await writeFile(storagePath, file.buffer);

    const fileHash = sha256Hex(file.buffer);
    const { match, song } = await this.songsService.findMatch(fileHash);
    const record = await this.audioRepository.save(
      this.audioRepository.create({
        originalFileName: file.originalname,
        storagePath,
        blockchainHash: fileHash,
        blockchainMatch: match,
        matchedSongId: song?.id ?? null,
      }),
    );
    await this.audioQueue.add({
      metadataId: record.id,
      filePath: storagePath,
    });
    const [verification] = await this.toVerifications([record]);
    return verification;
  }

  async saveAiResult(body: AiResultBody): Promise<void> {
    if (body.status === 'failed') {
      await this.audioRepository.update(body.metadataId, {
        status: 'failed',
        aiError: body.error,
      });
    } else {
      await this.audioRepository.update(body.metadataId, {
        status: 'completed',
        manipulationScore: body.score,
        isManipulated: body.isManipulated,
        label: body.label,
        segments: body.segments,
        modelVersion: body.modelVersion,
      });
    }
    this.logger.log(`AI result for ${body.metadataId}: ${body.status}.`);
  }

  /** The newest verifications, plus totals over all of them. */
  async listVerifications(limit: number): Promise<VerificationListResponse> {
    const [records, total, manipulated] = await Promise.all([
      this.audioRepository.find({ order: { createdAt: 'DESC' }, take: limit }),
      this.audioRepository.count(),
      this.audioRepository.count({ where: { isManipulated: true } }),
    ]);
    return { items: await this.toVerifications(records), total, manipulated };
  }

  async getVerification(id: string): Promise<VerificationResponse | null> {
    const record = await this.audioRepository.findOne({ where: { id } });
    if (!record) {
      return null;
    }
    const [verification] = await this.toVerifications([record]);
    return verification;
  }

  private async toVerifications(
    records: AudioMetadata[],
  ): Promise<VerificationResponse[]> {
    const songIds = records.flatMap((record) => record.matchedSongId ?? []);
    const songs = await this.songsService.findByIds(songIds);
    // The current block is only needed for the proof of registered files.
    const currentBlock = records.some((r) => r.blockchainMatch === 'REGISTERED')
      ? await this.songsService.currentBlock()
      : null;
    return records.map((record) => {
      const song = songs.find((s) => s.id === record.matchedSongId) ?? null;
      return toVerificationResponse(record, song, currentBlock);
    });
  }
}
