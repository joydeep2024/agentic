import { Injectable, signal } from '@angular/core';

export interface ChatMessage {
  id: string;
  role: 'user' | 'assistant';
  content: string;
}

interface AgUiEvent {
  type: string;
  threadId?: string;
  thread_id?: string;
  runId?: string;
  run_id?: string;
  messageId?: string;
  message_id?: string;
  delta?: string;
  message?: string;
}

@Injectable({ providedIn: 'root' })
export class AgUiService {
  private readonly agentUrl = '/agent';
  private readonly threadId = `thread_${crypto.randomUUID()}`;
  private abortController: AbortController | null = null;

  readonly messages = signal<ChatMessage[]>([]);
  readonly isStreaming = signal<boolean>(false);
  readonly error = signal<string | null>(null);

  async sendMessage(prompt: string): Promise<void> {
    const trimmed = prompt.trim();
    if (!trimmed || this.isStreaming()) {
      return;
    }

    this.error.set(null);
    this.isStreaming.set(true);

    const userMsg: ChatMessage = {
      id: `msg_${crypto.randomUUID()}`,
      role: 'user',
      content: trimmed,
    };

    const updatedHistory = [...this.messages(), userMsg];
    this.messages.set(updatedHistory);

    const payload = {
      thread_id: this.threadId,
      run_id: `run_${crypto.randomUUID()}`,
      state: {},
      messages: updatedHistory.map((m) => ({
        id: m.id,
        role: m.role,
        content: m.content,
      })),
      tools: [],
      context: [],
      forwarded_props: {},
    };

    this.abortController = new AbortController();
    let activeAssistantId: string | null = null;

    try {
      const response = await fetch(this.agentUrl, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          Accept: 'text/event-stream',
        },
        body: JSON.stringify(payload),
        signal: this.abortController.signal,
      });

      if (!response.ok || !response.body) {
        throw new Error(`HTTP ${response.status}: ${response.statusText}`);
      }

      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = '';

      while (true) {
        const { done, value } = await reader.read();
        if (done) {
          break;
        }

        buffer += decoder.decode(value, { stream: true });
        const frames = buffer.split('\n\n');
        buffer = frames.pop() ?? '';

        for (const frame of frames) {
          const dataLines = frame
            .split('\n')
            .filter((line) => line.startsWith('data:'))
            .map((line) => line.slice(5).trim());

          if (dataLines.length === 0) {
            continue;
          }

          const rawJson = dataLines.join('\n');
          if (!rawJson || rawJson === '[DONE]') {
            continue;
          }

          const event = JSON.parse(rawJson) as AgUiEvent;
          activeAssistantId = this.handleEvent(event, activeAssistantId);
        }
      }
    } catch (err: unknown) {
      if ((err as { name?: string })?.name !== 'AbortError') {
        const msg = err instanceof Error ? err.message : 'Stream failed';
        this.error.set(msg);
      }
    } finally {
      this.isStreaming.set(false);
      this.abortController = null;
    }
  }

  stopStream(): void {
    this.abortController?.abort();
  }

  private handleEvent(event: AgUiEvent, activeAssistantId: string | null): string | null {
    const msgId = event.messageId ?? event.message_id ?? `msg_${crypto.randomUUID()}`;

    switch (event.type) {
      case 'TEXT_MESSAGE_START': {
        const exists = this.messages().some((m) => m.id === msgId);
        if (!exists) {
          this.messages.update((list) => [
            ...list,
            { id: msgId, role: 'assistant', content: '' },
          ]);
        }
        return msgId;
      }

      case 'TEXT_MESSAGE_CONTENT': {
        const delta = event.delta ?? '';
        const targetId = activeAssistantId ?? msgId;

        this.messages.update((list) => {
          const idx = list.findIndex((m) => m.id === targetId);
          if (idx === -1) {
            return [...list, { id: targetId, role: 'assistant', content: delta }];
          }
          const copy = [...list];
          copy[idx] = { ...copy[idx], content: copy[idx].content + delta };
          return copy;
        });
        return targetId;
      }

      case 'TEXT_MESSAGE_END':
      case 'RUN_FINISHED':
        return null;

      case 'RUN_ERROR':
        this.error.set(event.message ?? 'Agent reported an error');
        return null;

      default:
        return activeAssistantId;
    }
  }
}
