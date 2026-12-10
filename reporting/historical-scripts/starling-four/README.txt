Starling: расширение масштабирования до четырёх узлов

Используются неизменённые бинарные файлы MPI/hybrid из итоговой серии:
GCC10.3.1, AVX-512, FP64, два временных слоя, без fast-math.
Сравнение компиляторов не показало общего преимущества GCC13 на Starling.

Одна эксклюзивная заявка Slurm high, 4 узла, лимит15 минут.
Физических ядер на узле48, SMT-контексты в расчётах не используются.
MPI: 48/96/192 процесса на 1/2/4 узлах.
Hybrid: 8/16/32 процесса x6 потоков, 48/96/192 ядра.
Дополнительно свои однопоточные базы MPI1 и hybrid1x1 в той же заявке.
Запуски на 1 и 2 узлах ограничены соответствующей частью выданных 4 узлов.
Узлы не выбираются вне allocation, запуск на frontend не выполняется.

Сетки128/256/512, L=1 и pi, 20 шагов, прогрев+7 повторов с перемешиванием.
Проверяются аналитическая/модальная ошибки, число процессов и потоков,
реальные CPU-affinity и отсутствие пересечения CPU между MPI-процессами.

Из корня удалённого проекта:
  mkdir -p experiments/starling-four/bin
  cp experiments/final-20261117/bin/mpi experiments/starling-four/bin/
  cp experiments/final-20261117/bin/hybrid experiments/starling-four/bin/
  cp experiments/final-20261117/build-provenance.txt experiments/starling-four/
  sbatch experiments/starling-four/run.slurm
После получения завершённого каталога:
  python3 experiments/starling-four/analyze.py results/starling-four-JOB

S — ускорение относительно своей однопоточной базы; E=S/число ядер.
R — ускорение относительно того же backend на одном полном узле (48 ядер).
Enode=R/число узлов — эффективность масштабирования от 1 до 2/4 узлов.
