import { Component, inject, signal } from '@angular/core';
import { FormsModule } from '@angular/forms';
import { AgUiService } from './ag-ui.service';

@Component({
  selector: 'app-root',
  standalone: true,
  imports: [FormsModule],
  templateUrl: './app.html',
  styleUrl: './app.css',
})
export class App {
  protected readonly agUi = inject(AgUiService);
  protected readonly draft = signal<string>('');

  protected async onSubmit(event: Event): Promise<void> {
    event.preventDefault();
    const text = this.draft();
    if (!text.trim()) {
      return;
    }
    this.draft.set('');
    await this.agUi.sendMessage(text);
  }
}