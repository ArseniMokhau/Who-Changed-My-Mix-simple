import { Body, Controller, Post } from '@nestjs/common';
import { parseAiResultBody } from './ai-result';
import { AudioService } from './audio.service';

@Controller('audio')
export class AudioController {
  constructor(private readonly audioService: AudioService) {}

  /** Sent by the AI worker when it has listened to a file. */
  @Post('webhook/ai-result')
  async handleAiWebhook(@Body() body: unknown) {
    await this.audioService.saveAiResult(parseAiResultBody(body));
    return { success: true };
  }
}
