import { Component, ElementRef, computed, effect, inject, signal, viewChild } from '@angular/core';
import { ChatService, ChatTurn, Source } from './chat.service';
import { SpeechService } from './speech.service';

interface Message {
  role: 'user' | 'assistant';
  text: string;
  sources?: Source[];
  signature?: string;
  error?: boolean;
}

const SUGGESTIONS = [
  "Qu'est-ce que SoWhen ?",
  'Quels services proposez-vous ?',
  'Travaillez-vous avec Unreal Engine ?',
  'Faites-vous de la réalité virtuelle ?',
];

@Component({
  selector: 'app-root',
  templateUrl: './app.html',
  styleUrl: './app.css',
})
export class App {
  private readonly chat = inject(ChatService);
  protected readonly speech = inject(SpeechService);

  protected readonly suggestions = SUGGESTIONS;
  protected readonly messages = signal<Message[]>([]);
  protected readonly draft = signal('');
  protected readonly pending = signal(false);
  protected readonly canSend = computed(() => !!this.draft().trim() && !this.pending());

  private readonly scroller = viewChild<ElementRef<HTMLElement>>('scroller');
  private dictationBase = '';

  constructor() {
    effect(() => {
      this.messages();
      this.pending();
      const el = this.scroller()?.nativeElement;
      if (el) setTimeout(() => el.scrollTo({ top: el.scrollHeight, behavior: 'smooth' }));
    });
  }

  protected onInput(event: Event): void {
    this.draft.set((event.target as HTMLTextAreaElement).value);
  }

  protected onKeydown(event: KeyboardEvent): void {
    if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) {
      event.preventDefault();
      this.send();
    }
  }

  protected useSuggestion(text: string): void {
    this.draft.set(text);
    this.send();
  }

  protected send(): void {
    const question = this.draft().trim();
    if (!question || this.pending()) return;
    if (this.speech.listening()) this.speech.stop();

    // Historique = tours précédents réussis (les erreurs ne comptent pas).
    const history: ChatTurn[] = this.messages()
      .filter((m) => !m.error)
      .map((m) =>
        m.role === 'assistant'
          ? { role: m.role, content: m.text, signature: m.signature }
          : { role: m.role, content: m.text },
      );

    this.messages.update((list) => [...list, { role: 'user', text: question }]);
    this.draft.set('');
    this.pending.set(true);

    this.chat.ask(question, history).subscribe({
      next: (reply) => {
        this.messages.update((list) => [
          ...list,
          {
            role: 'assistant',
            text: reply.answer,
            sources: reply.sources,
            signature: reply.signature,
          },
        ]);
        this.pending.set(false);
      },
      error: (err: Error) => {
        this.messages.update((list) => [
          ...list,
          { role: 'assistant', text: err.message, error: true },
        ]);
        this.pending.set(false);
      },
    });
  }

  protected toggleMic(): void {
    if (this.speech.listening()) {
      this.speech.stop();
      return;
    }
    this.dictationBase = this.draft().trim();
    this.speech.start((text) => {
      this.draft.set(this.dictationBase ? `${this.dictationBase} ${text}` : text);
    });
  }

  protected reset(): void {
    if (this.speech.listening()) this.speech.stop();
    this.messages.set([]);
    this.draft.set('');
  }
}
