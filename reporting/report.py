#!/usr/bin/env python3
import os, json, math, statistics, csv
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR', '/tmp/hpc-matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from layout import *
import layout
ROOT=Path(__file__).resolve().parents[1]
FIG=ROOT/'reporting/figures'; FIG.mkdir(exist_ok=True)
layout.FIG=FIG
OUT=ROOT/'reports/variant1-final-20261210.pdf'
load=lambda x: json.loads((ROOT/'results'/x).read_text())
old=load('historical-cpu/summary.json'); old=[r for r in old if not r['auxiliary'] and r['backend']!='cuda']
cpu=load('capacity-full-20261210/summary.json')['summary']
assert load('capacity-full-20261210/audit.json')['status']=='PASS'
gpu=[dict(r,gpus=r['processes']) for r in cpu if r['kind']=='cuda']
base={r['n']:r for r in cpu if r['kind']=='serial'}
f=lambda x:'%.6f'%x
e=lambda x:'%.3e'%x
p('Московский государственный университет<br/>имени М. В. Ломоносова',C)
p('Факультет вычислительной математики и кибернетики',C)
story.append(Spacer(1,100))
p('Отчёт о выполнении задания № 2',H)
p('Суперкомпьютерное моделирование и технологии<br/>Трёхмерное волновое уравнение. Вариант 1<br/>OpenMP · MPI · MPI + OpenMP · MPI + CUDA',C)
story.append(Spacer(1,95))
p('Архипов Кирилл Иванович<br/>Группа 624',C)
story.append(Spacer(1,90));p('Москва, 2026<br/>Редакция от 10 декабря',C)
mathtext=(ROOT/'reporting/math.inc').read_text().replace('выполняются K=20 шагов.','в ноябрьской серии выполняются K=20 шагов. В основной декабрьской серии K=18 для n=1000 и K=7 для n=1264.')
mathtext=mathtext.replace('Таблицы используют 128³, 256³ и 512³ именно точек, включая границы.', 'В таблицах n означает число точек по оси, включая границы; это относится и к большим сеткам 1000³ и 1264³.')
exec(mathtext)
start('2. Методика и оборудование')
table(['Параметр','Polus','Starling'],[
['CPU узла','2 × POWER8, по 10 ядер','2 × Xeon Gold 6336Y, по 24 ядра'],
['SMT','До 8 потоков на ядро; для 160 потоков использован узел с SMT8','2 потока на ядро'],
['GPU узла','2 × Tesla P100, 16 GiB','В измерениях не использовались'],
['Инструменты','GCC 13.4; Open MPI 4.0.0; CUDA 10.2','GCC 10.3.1; MPICH 4.3.0'],
['Вычисления','FP64, -O3, без fast-math','FP64, -O3, без fast-math']], [1,2,2])
p('Измерения выполнены через штатные планировщики на эксклюзивно выделенных узлах. Сначала потоки закреплялись за разными физическими ядрами, затем использовались SMT-контексты. Все приведённые результаты получены измерением; ожидаемые значения не подставлялись.')
p('Ноябрьская серия CPU сохранена для сеток 128³, 256³, 512³ и L=1, π: один прогрев и пять измерений. Отдельная серия Starling на четырёх узлах содержит семь измерений. Основная декабрьская серия Polus использует 1000³ (18 шагов) и 1264³ (7 шагов), L=1: один прогрев и три измерения. Все CPU-реализации и GPU измерены в одном эксклюзивном выделении. Предварительные эксперименты кратко описаны отдельно.')
p('В таблицах приведены медианы времени и максимальная абсолютная погрешность среди повторов. Время решения t включает инициализацию поля, временные шаги, обмены и проверку ошибки. Подготовка памяти и MPI исключена. Полное время tпол отсчитывается от начала main до завершения освобождения ресурсов и MPI_Finalize; запуск mpirun в него не входит.')
p('Основные ускорения S=tserial/t рассчитаны относительно отдельной последовательной программы. E=100·S/q для CPU, где q=p·tпотоков; для GPU E=100·S/g. Последняя величина является условным отношением к CPU-базе, а не процентом загрузки GPU, поэтому может превышать 100%. Дополнительно для GPU приведено масштабирование относительно одного GPU.')
p('В ноябрьской последовательной версии использовалась SIMD-векторизация без команды потоков OpenMP. В декабрьской базе нет MPI и OpenMP-директив. Эти серии не объединяются в одно сравнение. Для двухузловых CPU-строк Polus используется последовательная база ноябрьского одноузлового выделения; измерения выполнены в разные выделения. Исходные времена и прежние ускорения сохранены в данных архива.')
for sec,kind,title in [(3,'omp','OpenMP'),(4,'mpi','MPI'),(5,'hybrid','MPI + OpenMP')]:
 start(f'{sec}. {title}')
 descriptions={
 'omp':'Два внешних цикла объединены collapse(2), строки распределены schedule(static). Внутренний цикл проходит по непрерывной координате и векторизуется. Число операций для каждой внутренней точки одинаково. Редукция max объединяет ошибки; завершение parallel for синхронизирует потоки.',
 'mpi':'Область разделена на прямоугольные блоки посредством MPI_Dims_create и MPI_Cart_create. Перед шагом соседям передаются грани текущего слоя. Для обменов используются MPI_Sendrecv и постоянные буферы упаковки. В конце MPI_Allreduce объединяет максимальную ошибку и время.',
 'hybrid':'В каждом MPI-блоке строки распределены между потоками OpenMP. MPI_THREAD_FUNNELED разрешает MPI-вызовы только главному потоку. Перед обменами и последующим вычислением обеспечена синхронизация. В ноябрьских измерениях при малом числе процессов использовались производные MPI-типы, при большем — упаковка граней; конкретные варианты сохранены в протоколах.'}
 p(descriptions[kind])
 p('На CPU хранятся два временных слоя: предыдущий перезаписывается новым, соседние значения читаются только из текущего. Класс Field скрывает дополнительные граничные ячейки. Таблицы синусов и постоянные коэффициенты подготовлены заранее.')
 for cluster in ['polus','starling']:
  for L in [1,math.pi]:
   start(f'{sec}. {title}: {cluster.capitalize()}, L='+('1' if L==1 else 'π'))
   rows=[]
   rs=sorted([r for r in old if r['backend']==kind and r['cluster']==cluster and r['length']==L],key=lambda r:(r['n'],r['ranks']*r['threads'],r['ranks']))
   for r in rs:
    b=next(x for x in old if x['backend']=='serial' and x['cluster']==cluster and x['n']==r['n'] and x['length']==L)
    s=b['median']/r['median'];q=r['ranks']*r['threads']
    rows.append([r['n'],f"{r['ranks']}×{r['threads']}",r['nodes'],f(r['median']),f'{s:.2f}',f'{100*s/q:.1f}',e(r['error'])])
   p('Ноябрьская серия: 20 шагов, пять повторов. p×t — процессы × потоки; H — узлы.',SM)
   table(['n','p×t','H','t, с','S','E, %','δ'],rows,[.5,.7,.3,1,.6,.7,1.1])
 start(f'{sec}. {title}: большие сетки Polus')
 table(['n / шаги','p×t','t, с','tпол, с','S','δ'],[[f"{r['n']} / {r['steps']}",f"{r['processes']}×{r['threads']}",f(r['seconds']),f(r['program_seconds']),f"{r['speedup']:.2f}",e(r['max_error'])] for r in cpu if r['kind']==kind],[1,.7,1,1,.6,1.1])
 if kind!='omp':
  p('Дополнительная ноябрьская серия Starling: четыре узла, до 192 физических ядер. Семь повторов; 20 шагов. Здесь приведены времена без подстановки последовательной базы из другого выделения.',SM)
  extra=list(csv.DictReader((ROOT/'results/historical-cpu/starling-four.csv').open()))
  table(['n','L','p×t','H','t, с','δ'],[[r['n'],'1' if float(r['length'])==1 else 'π',r['ranks']+'×'+r['threads'],r['nodes'],f(float(r['median'])),e(float(r['max_error']))] for r in extra if r['backend']==kind and int(r['ranks'])*int(r['threads'])>=48],[.5,.4,.7,.3,1,1.2])
exec((ROOT/'reporting/latest_cuda.inc').read_text())
start('7. Графики ускорения и эффективности')
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8})
for cluster in ['polus','starling']:
 for backend in ['omp','mpi','hybrid']:
  figobj,axs=plt.subplots(1,2,figsize=(8,3))
  for n in [128,256,512]:
   rs=sorted([r for r in old if (r['cluster'],r['backend'],r['n'],r['length'])==(cluster,backend,n,1)],key=lambda r:(r['ranks']*r['threads'],r['ranks']))
   b=next(r['median'] for r in old if (r['cluster'],r['backend'],r['n'],r['length'])==(cluster,'serial',n,1))
   q=[r['ranks']*r['threads'] for r in rs];s=[b/r['median'] for r in rs]
   for ax,y in zip(axs,[s,[100*v/x for v,x in zip(s,q)]]):ax.plot(q,y,'o-',ms=3,label=str(n)+'³');ax.grid(alpha=.3);ax.set_xlabel('q = процессы × потоки');ax.legend()
  axs[0].set_ylabel('S = tserial / t');axs[1].set_ylabel('E, %');figobj.suptitle(cluster.capitalize()+' / '+backend)
  figobj.tight_layout();name=cluster+'-'+backend+'.png';figobj.savefig(FIG/name,dpi=160);plt.close(figobj);fig(name,'Ноябрьская серия, L=1. Для гибрида одинаковое q может соответствовать разным раскладкам.',180)
figobj,axs=plt.subplots(1,2,figsize=(8,3))
for n in [1000,1264]:
 rs=[r for r in gpu if r['n']==n];x=[r['gpus'] for r in rs];s=[base[n]['seconds']/r['seconds'] for r in rs]
 for ax,y in zip(axs,[s,[100*v/g for v,g in zip(s,x)]]):ax.plot(x,y,'o-',label=str(n)+'³');ax.set_xlabel('GPU');ax.set_xticks([1,2]);ax.grid(alpha=.3);ax.legend()
axs[0].set_ylabel('S = tserial / t');axs[1].set_ylabel('E = 100 S / GPU, %');figobj.tight_layout();figobj.savefig(FIG/'cuda.png',dpi=160);plt.close(figobj);fig('cuda.png','Основная декабрьская серия CUDA; последовательная CPU-база из того же выделения.',180)
start('8. Итоги и корректность')
p('Для CPU были сохранены два временных слоя, векторизация непрерывного внутреннего цикла, предварительное вычисление синусов и коэффициентов. Были сравнены компиляторы, способы упаковки MPI-граней, размещение данных и совмещение обменов. Экспериментальные способы выравнивания страниц и принудительного NUMA-размещения в итоговую CPU-версию не включены. Двойная точность сохранена во всех итоговых измерениях.')
p('SMT не обеспечивает пропорционального ускорения: потоки делят исполнительные устройства и пропускную способность памяти. Сверхлинейное ускорение отдельных CPU-конфигураций не является доказательством улучшения кеширования. Для установления причины требуются аппаратные счётчики; здесь приведены только наблюдаемые времена.')
p('В CUDA использован регистровый обход с выбранной глубиной, редукция без shared memory и перекрытие внутренних вычислений с обменами. Переход на два слоя позволил увеличить размеры сеток до почти полного заполнения памяти GPU. Сравнение с полным CPU-узлом проведено на одинаковых задачах. Полное время содержит расходы подготовки и завершения, поэтому рассматривается отдельно от времени решения.')
p('Корректность проверялась по аналитическому решению и точному дискретному собственному режиму. Дополнительно проверялись полные несимметричные поля, первый и обычный шаги, граничные и внутренние ядра, а также редукция известных максимумов. Итоговая CUDA-сборка проверена для sm_35 и sm_60, на одном, двух и четырёх GPU; cuda-memcheck не обнаружил ошибок. Малые тесты не заменяют измерения больших сеток: для последних погрешность указана в каждой таблице.')
p('Ноябрьские CPU-таблицы относятся к сохранённой версии исходников; основные декабрьские CPU/GPU-результаты — к согласованной серии текущих реализаций. Дополнительные четырёх-GPU измерения относятся к отдельному выделению. Новая CUDA-версия не перемерялась для всей ноябрьской матрицы 128³–512³ и L=π. Поэтому такие результаты ей не приписываются. Размер области L не следует путать с физическим конечным временем Kτ.')
p('Источник постановки: задание 2, вариант 1, «Суперкомпьютерное моделирование и технологии», 2026; рекомендации Task_GPU_2026. Исходники и данные: github.com/kirill3008/msu-hpc-wave-2026.',SM)
start('Приложение А. Исходный код итоговой версии')
p('Приведены все вычислительные и общие модули. В OpenMP collapse(2) объединяет внешние циклы, schedule(static) распределяет строки, simd задаёт векторизацию, reduction(max:...) объединяет максимумы. MPI-вызовы гибридной версии выполняются главным потоком. Исторический CPU-снимок для ноябрьских измерений сохранён отдельно в архиве.')
files=['wave_omp.cpp','wave_mpi.cpp','wave_hybrid.cpp','wave_cuda.cu','wave_serial.cpp','common.h','common.cc','mpi_common.h','mpi_common.cc','cuda_common.cuh','rolling.cuh','warp_reduce.cuh','gpu_profile.cuh','profile.h']
for i,name in enumerate(files,1):
 start(f'А.{i}. '+name);story.extend(highlighted_source((ROOT/'src'/name).read_text()))
def footer(c,d):
 c.setFont('D',7);c.drawString(52,25,'Архипов К. И., 624 · Волновое уравнение · 2026');c.drawRightString(A4[0]-52,25,str(d.page))
Doc(str(OUT),pagesize=A4,leftMargin=52,rightMargin=52,topMargin=45,bottomMargin=45,title='Вариант 1. Итоговый отчёт',author='Архипов Кирилл Иванович').build(story,onFirstPage=footer,onLaterPages=footer)
print(OUT)
