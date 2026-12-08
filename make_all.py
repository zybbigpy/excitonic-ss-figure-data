"""Regenerate every figure of the main text and the Supplemental Material into output/.

usage: python make_all.py            all figures
       python make_all.py Fig2 FigS4 only the named figures
"""
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent
SCRIPTS = {
    'Fig1': 'main/Fig1_setup/plot_fig1.py',
    'Fig2': 'main/Fig2_texture/plot_fig2.py',
    'Fig3': 'main/Fig3_criterion/plot_fig3.py',
    'Fig4': 'main/Fig4_states/plot_fig4.py',
    'Fig5': 'main/Fig5_modes/plot_fig5.py',
    'FigS1': 'SM/FigS1_phase_atlas/plot_figS1.py',
    'FigS2': 'SM/FigS2_criterion_boundary/plot_figS2.py',
    'FigS3': 'SM/FigS3_dWC_phonons/plot_figS3.py',
    'FigS4': 'SM/FigS4_bilocal_pairing/plot_figS4.py',
    'FigS5': 'SM/FigS5_handedness/plot_figS5.py',
    'FigS6': 'SM/FigS6_ssgamma_states/plot_figS6.py',
    'FigS7': 'SM/FigS7_ssgamma_texture/plot_figS7.py',
    'FigS8': 'SM/FigS8_berry_convergence/plot_figS8.py',
}

if __name__ == '__main__':
    names = sys.argv[1:] or list(SCRIPTS)
    unknown = [n for n in names if n not in SCRIPTS]
    if unknown:
        sys.exit(f'unknown figure(s): {unknown}; choose from {list(SCRIPTS)}')
    failed = []
    for name in names:
        t0 = time.time()
        r = subprocess.run([sys.executable, str(REPO/SCRIPTS[name])], cwd=REPO, capture_output=True, text=True)
        ok = r.returncode == 0 and (REPO/'output'/f'{name}.pdf').exists()
        print(f'{name:6s} {"ok " if ok else "FAILED"} {time.time()-t0:5.1f} s  {SCRIPTS[name]}')
        if not ok:
            failed.append(name); print(r.stdout[-2000:], r.stderr[-4000:])
    sys.exit(1 if failed else 0)
