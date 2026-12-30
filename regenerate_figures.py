from pathlib import Path
import runpy
p=Path(__file__).resolve().parent
for name in ('regenerate_core_figures.py','regenerate_additional_figures.py'):
    runpy.run_path(str(p/name),run_name='__main__')
print('Regenerated all seven numbered figures and graphical abstract.')
