import { HttpClient, HttpErrorResponse } from '@angular/common/http';
import { Injectable, inject } from '@angular/core';
import { Observable, catchError, throwError, timeout } from 'rxjs';

export interface Source {
  id: string;
  score: number;
}

export interface ChatTurn {
  role: 'user' | 'assistant';
  content: string;
  /** Signature reçue avec la réponse : l'API ignore un tour assistant sans elle. */
  signature?: string;
}

export interface ChatReply {
  answer: string;
  sources: Source[];
  signature: string;
}

const MAX_HISTORY = 12;
const TIMEOUT_MS = 180_000;

@Injectable({ providedIn: 'root' })
export class ChatService {
  private readonly http = inject(HttpClient);

  ask(question: string, history: ChatTurn[]): Observable<ChatReply> {
    return this.http
      .post<ChatReply>('/api/chat', { question, history: history.slice(-MAX_HISTORY) })
      .pipe(
        timeout(TIMEOUT_MS),
        catchError((err) => throwError(() => new Error(this.explain(err)))),
      );
  }

  private explain(err: unknown): string {
    if (err instanceof HttpErrorResponse) {
      switch (err.status) {
        case 0:
          return "Impossible de joindre l'API. Vérifie qu'elle est lancée (port 8000).";
        case 401:
          return "Accès refusé par l'API : le jeton configuré dans proxy.conf.js est invalide.";
        case 422:
          return 'Question invalide (vide ou trop longue, 2000 caractères max).';
        case 502:
        case 504:
          return "L'API ne répond pas (proxy). Vérifie qu'elle tourne sur le port 8000.";
        case 503:
          return err.error?.detail ?? "Le serveur de génération n'est pas disponible.";
        default:
          return `Erreur ${err.status} côté API.`;
      }
    }
    if (err instanceof Error && err.name === 'TimeoutError') {
      return 'La réponse prend trop de temps (plus de 3 minutes). Réessaie.';
    }
    return 'Une erreur inattendue est survenue.';
  }
}
