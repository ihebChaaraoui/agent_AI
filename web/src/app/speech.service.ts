import { Injectable, signal } from '@angular/core';

// Types minimaux : lib.dom.d.ts ne déclare pas (encore) SpeechRecognition.
interface SpeechRecognitionResultLike {
  readonly isFinal: boolean;
  readonly 0: { readonly transcript: string };
}
interface SpeechRecognitionEventLike {
  readonly resultIndex: number;
  readonly results: ArrayLike<SpeechRecognitionResultLike>;
}
interface SpeechRecognitionLike {
  lang: string;
  continuous: boolean;
  interimResults: boolean;
  onresult: ((e: SpeechRecognitionEventLike) => void) | null;
  onerror: ((e: { error: string }) => void) | null;
  onend: (() => void) | null;
  start(): void;
  stop(): void;
}
type SpeechRecognitionCtor = new () => SpeechRecognitionLike;

const ERRORS: Record<string, string> = {
  'not-allowed': "Accès au micro refusé. Autorise-le dans la barre d'adresse du navigateur.",
  'service-not-allowed': 'La dictée est bloquée par le navigateur.',
  'no-speech': "Je n'ai rien entendu. Réessaie en parlant plus près du micro.",
  'audio-capture': 'Aucun micro détecté.',
  network: 'La dictée nécessite une connexion internet (service du navigateur).',
};

/** Dictée vocale via la Web Speech API (Chrome / Edge / Safari). */
@Injectable({ providedIn: 'root' })
export class SpeechService {
  readonly supported: boolean;
  readonly listening = signal(false);
  readonly error = signal('');

  private readonly Ctor: SpeechRecognitionCtor | undefined;
  private recognition: SpeechRecognitionLike | null = null;

  constructor() {
    const w = window as unknown as {
      SpeechRecognition?: SpeechRecognitionCtor;
      webkitSpeechRecognition?: SpeechRecognitionCtor;
    };
    this.Ctor = w.SpeechRecognition ?? w.webkitSpeechRecognition;
    this.supported = !!this.Ctor;
  }

  /**
   * Démarre l'écoute. `onText` reçoit à chaque fois le texte dicté depuis le
   * début de la session (provisoire + final), à ajouter à ce qui était déjà saisi.
   */
  start(onText: (text: string) => void): void {
    if (!this.Ctor || this.listening()) return;
    this.error.set('');
    const rec = new this.Ctor();
    rec.lang = 'fr-FR';
    rec.continuous = true;
    rec.interimResults = true;
    rec.onresult = (e) => {
      let text = '';
      for (let i = 0; i < e.results.length; i++) text += e.results[i][0].transcript;
      onText(text.trim());
    };
    rec.onerror = (e) => {
      if (e.error !== 'aborted') this.error.set(ERRORS[e.error] ?? `Erreur de dictée (${e.error}).`);
    };
    rec.onend = () => {
      this.listening.set(false);
      this.recognition = null;
    };
    this.recognition = rec;
    try {
      rec.start();
      this.listening.set(true);
    } catch {
      this.listening.set(false);
      this.recognition = null;
    }
  }

  stop(): void {
    this.recognition?.stop();
  }
}
