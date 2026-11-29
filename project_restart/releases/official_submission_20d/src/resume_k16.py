"""Add epoch checkpoints around the original K16 loop without changing its updates."""
from pathlib import Path

import torch


def install(reproduction):
    original_install = reproduction.install_progress_logging

    def install_logging(source):
        context = original_install(source)
        original_epoch = source.train_epoch_fn
        calls = {}

        def epoch(model, X, Y, tid, order, opt, device):
            name = context['model']
            index = calls.get(name, 0)
            calls[name] = index+1
            path = Path(source.OUT)/(name+'.epoch_resume.pth')
            saved = torch.load(path, map_location=device, weights_only=True) if path.exists() else None
            if saved is not None:
                if saved['model_name'] != name or saved['rows'] != len(X):
                    raise ValueError('Resume recipe identity mismatch')
                if index < saved['completed_epochs']:
                    model.load_state_dict(saved['model'])
                    opt.load_state_dict(saved['optimizer'])
                    torch.set_rng_state(saved['cpu_rng'].cpu())
                    torch.cuda.set_rng_state_all([s.cpu() for s in saved['cuda_rng']])
                    context['epoch'] = index+1
                    print('Restored completed epoch', name, index+1, flush=True)
                    return saved['losses'][index]
            loss = original_epoch(model, X, Y, tid, order, opt, device)
            losses = saved['losses'][:] if saved else []
            if len(losses) != index:
                raise ValueError('Resume epoch sequence mismatch')
            losses.append(loss)
            state = {'model_name': name, 'rows': len(X), 'completed_epochs': index+1,
                     'losses': losses, 'model': model.state_dict(), 'optimizer': opt.state_dict(),
                     'cpu_rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state_all()}
            temporary = path.with_suffix('.pending.pth')
            torch.save(state, temporary)
            temporary.replace(path)
            print('Saved completed epoch', name, index+1, flush=True)
            return loss

        source.train_epoch_fn = epoch
        return context

    reproduction.install_progress_logging = install_logging
