import fs from 'node:fs/promises';
import path from 'node:path';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';

const RUNTIME = '/Users/zuha/.cache/codex-runtimes/codex-primary-runtime/dependencies';
process.env.RUNTIME_NODE_MODULES = path.join(RUNTIME, 'node/node_modules');
const require = createRequire(path.join(process.env.RUNTIME_NODE_MODULES, 'package.json'));
const sharp = require('sharp');
const { Presentation, PresentationFile } = await import(require.resolve('@oai/artifact-tool'));
const SKILL = '/Users/zuha/.codex/plugins/cache/openai-primary-runtime/presentations/26.905.11957/skills/presentations';
const { resolvePresentationFont, applyPresentationChartFont, finalizePresentation } = await import(path.join(SKILL, 'container_tools/artifact_tool_utils.mjs'));
const BUILD = path.dirname(fileURLToPath(import.meta.url));
const WORK = path.dirname(BUILD);
const ROOT = path.resolve(WORK, '../../..');
const ASSETS = path.join(BUILD, 'assets');
const family = resolvePresentationFont({ fontFamily: 'Arial' });
const C = { navy:'#091B2A', ink:'#142735', grey:'#526674', pale:'#EAF1F4', blue:'#147CBA', orange:'#C96A27', purple:'#776092', teal:'#087F7A', white:'#FFFFFF' };
const P = Presentation.create({ slideSize:{width:1280,height:720} });
const slideInfo = [];
const dataNotes = 'Числа и научные оговорки: текущая go3055_jwst_sbf_article_short_humanized.tex; рисунки и таблицы — сохранённые продукты этой репозитории. Научный пайплайн не перезапускался.';

// CSV read only: no science recalculation, only selection of saved columns.
function csv(text) {
  const rows=[]; let row=[], s='', quoted=false;
  for(let i=0;i<text.length;i++) {
    const c=text[i];
    if(c==='"') { if(quoted && text[i+1]==='"'){s+='"';i++;} else quoted=!quoted; }
    else if(c===','&&!quoted){row.push(s);s='';}
    else if(c==='\n'&&!quoted){row.push(s.replace(/\r$/,''));rows.push(row);row=[];s='';}
    else s+=c;
  }
  if(s||row.length){row.push(s);rows.push(row);}
  const header=rows.shift(); return rows.filter(r=>r.length===header.length).map(r=>Object.fromEntries(header.map((k,i)=>[k,r[i]])));
}
const readCSV=async p=>csv(await fs.readFile(path.join(ROOT,p),'utf8'));
const A='materials/baseline/F150W/analysis/tables/';
const B='materials/baseline/F090W/analysis/tables/';
const cal150=await readCSV(A+'go3055_calibration_table.csv');
const cal090=await readCSV(A+'go3055_article_measurements_f090w.csv');
const dist=await readCSV(A+'go3055_final_distances_error_components.csv');
const loo150=(await readCSV(A+'go3055_distance_predictions_full_errors.csv')).filter(r=>r.model==='constant');
const loo090=(await readCSV(B+'go3055_f090w_distance_error_budget.csv')).filter(r=>r.model==='linear');
const spectrumPath='runs/F150W/spectra/products/NGC_1380/b6f368cad65653d2/tables/';
const power=(await readCSV(spectrumPath+'power_spectra.csv')).filter(r=>r.ring==='inner' && r.branch==='normalized_full_3p5' && +r.k>=.04 && +r.k<=.25);
const fit=(await readCSV(spectrumPath+'fit_summary.csv')).find(r=>r.ring==='inner' && r.branch==='normalized_full_3p5' && +r.requested_kmin===.04);
const median=a=>{const v=[...a].sort((a,b)=>a-b);return (v[Math.floor((v.length-1)/2)]+v[Math.ceil((v.length-1)/2)])/2;};
const nf=(v,d=3)=>(Math.round((Number(v)+Number.EPSILON)*10**d)/10**d).toFixed(d).replace('.',',');

// Crop only published scientific source panels; no drawing or synthetic imagery.
await sharp(path.join(ASSETS,'jensen2021_page5.png')).extract({left:178,top:103,width:411,height:412}).png().toFile(path.join(ASSETS,'ic2597_original.png'));
await sharp(path.join(ASSETS,'jensen2021_page5.png')).extract({left:595,top:103,width:411,height:412}).png().toFile(path.join(ASSETS,'ic2597_residual.png'));
await sharp(path.join(ASSETS,'jensen2016_page9.png')).extract({left:70,top:326,width:719,height:675}).png().toFile(path.join(ASSETS,'jensen_m32.png'));
await sharp(path.join(ASSETS,'jensen2016_page9.png')).extract({left:793,top:326,width:677,height:675}).png().toFile(path.join(ASSETS,'jensen_ngc7768.png'));

function box(s,x,y,w,h,fill,line='none') {return s.shapes.add({geometry:'rect',position:{left:x,top:y,width:w,height:h},fill,line:{fill:line,width:0}});}
function text(s,str,x,y,w,h,size=28,color=C.ink,bold=false,align='left') {
  const t=s.shapes.add({name:str.slice(0,60),geometry:'textbox',position:{left:x,top:y,width:w,height:h},fill:'none',line:{fill:'none',width:0}});
  t.text=str; t.text.style={typeface:family,fontSize:size,color,bold,alignment:align,verticalAlignment:'top',autoFit:'none',wrap:'square',insets:{top:0,left:0,right:0,bottom:0}}; return t;
}
async function img(s,name,x,y,w,h,fit='contain',alt=name) {
  return s.images.add({blob:new Uint8Array(await fs.readFile(path.join(ASSETS,name))),contentType:name.endsWith('.jpg')?'image/jpeg':'image/png',position:{left:x,top:y,width:w,height:h},fit,alt});
}
function base(title,section='МЕТОД',dark=false) {
  const s=P.slides.add(); s.background.fill=dark?C.navy:C.white;
  text(s,section,56,28,1040,26,17,dark?'#AFC4CF':C.grey,true);
  text(s,title,56,72,1168,112,44,dark?C.white:C.ink,true);
  const n=P.slides.items.length;
  text(s,String(n).padStart(2,'0'),1168,681,56,22,17,dark?'#AFC4CF':C.grey,false,'right');
  slideInfo.push({number:n,title}); return s;
}
function note(s,str) {s.speakerNotes.textFrame.setText(str);}
function credit(s,str,dark=false,y=682) {text(s,str,56,y,1100,22,15,dark?'#AFC4CF':C.grey);}
function takeaway(s,str,y=610,dark=false) {text(s,str,56,y,1150,62,28,dark?'#D9E7ED':C.ink);}
function nativeChart(s,type,config) {
  // Embedded Excel sheets retain nine decimals, far below plotted precision.
  // The full-precision source CSV files are never changed.
  config.series=config.series.map(r=>({...r,...(r.values?{values:r.values.map(v=>Number(v.toFixed(9)))}:{}),...(r.xValues?{xValues:r.xValues.map(v=>Number(v.toFixed(9)))}:{})}));
  for(const r of config.series)if(r.dataLabelOverrides)r.dataLabelOverrides=r.dataLabelOverrides.map(d=>({...d,textStyle:{typeface:family,fontSize:config.dataLabels?.textStyle?.fontSize??17,fill:C.ink,...d.textStyle}}));
  for(const r of config.series)if(r.marker?.symbol!=='none' && r.fill)r.points=r.values.map((v,idx)=>({idx,fill:r.fill,line:{fill:r.fill,width:.5}}));
  if(config.xAxis)config.xAxis.tickLabelPosition='low';
  const ch=s.charts.add(type,{displayBlanksAs:'gap',chartFill:C.white,plotAreaFill:C.white,chartLine:{fill:'none',width:0},plotAreaLine:{fill:'none',width:0},...config});
  applyPresentationChartFont(ch,{fontFamily:family}); return ch;
}
const axis=(title,min,max,unit)=>({title:{text:title,textStyle:{typeface:family,fontSize:22,fill:C.ink}},min,max,majorUnit:unit,textStyle:{typeface:family,fontSize:21,fill:C.ink},line:{fill:'#98AAB5',width:1},majorGridlines:{fill:'#DFE7EC',width:1},numberFormatCode:'0.00'});
const envColor=e=>C[e==='Fornax'?'orange':e==='Other'?'purple':'blue'];
const envMarker=e=>'circle';
function envLegend(s,x=58,y=567){text(s,'● Virgo',x,y,170,31,23,C.blue,true);text(s,'● Fornax',x+178,y,170,31,23,C.orange,true);text(s,'● Другие',x+366,y,200,31,23,C.purple,true);}

// 01 — cover.
{
 const s=P.slides.add();s.background.fill=C.navy;
 await img(s,'ngc4889.jpg',430,0,850,720,'cover','NGC 4889: изображение Hubble, NASA & ESA');
 box(s,0,0,900,720,{type:'gradient',gradientKind:'linear',angleDeg:0,stops:[{offset:0,color:C.navy},{offset:65000,color:C.navy},{offset:100000,color:'#091B2A/0'}]});
 text(s,'SBF  /  JWST',60,55,690,34,24,'#AFC4CF',true);
 text(s,'Расстояния\nпо «зернистости»\nгалактик',60,147,960,260,60,C.white,true);
 text(s,'Флуктуации поверхностной яркости\nв F150W и F090W',64,443,760,85,31,'#E0EBF0');
 text(s,'И. А. Буканов\nФакультет космических исследований МГУ',64,583,900,72,23,C.white);
 text(s,'NGC 4889 · NASA & ESA',850,682,370,22,16,'#D9E7ED',false,'right');
 slideInfo.push({number:1,title:'Расстояния по «зернистости» галактик'});
 note(s,'Тема: калибровка SBF по данным JWST/NIRCam, GO-3055. Первые десять слайдов вводят метод; с 11-го — результаты работы. На заставке NGC4889, не объект нашей выборки. Изображение NASA & ESA, https://esahubble.org/images/heic1602a/; https://esahubble.org/copyright/ (CC BY4.0). '+dataNotes);
}
// 02 — motivation.
{
 const s=base('Нужны расстояния, а не только красные смещения','ЗАЧЕМ SBF');
 await img(s,'ngc4889.jpg',665,202,560,388,'cover');
 text(s,'vнабл = H₀D + vпек',56,209,610,75,40,C.teal,true);
 text(s,'Близкая Вселенная:\nпекулярные скорости мешают\nпереводить z в расстояние.',56,310,585,135,30);
 text(s,'Независимые расстояния нужны\nдля потоков галактик, светимостей\nи калибровки шкалы расстояний.',56,463,585,126,28);
 takeaway(s,'SBF использует неразрешённое звёздное население самой галактики.');
 credit(s,'Изображение: NASA & ESA');
 note(s,'SBF даёт фотометрический индикатор расстояния, не основанный на применении закона Хаббла к конкретному объекту. Скоростная формула — низкокрасносмещённое приближение, в согласованной системе отсчёта. Для абсолютных расстояний нужен внешний нуль-пункт. Источник физики SBF: Tonry, https://ned.ipac.caltech.edu/level5/March02/Tonry/Tonry1.html. Изображение NGC4889: https://esahubble.org/images/heic1602a/ (NASA & ESA).');
}
// 03 — original visual intuition.
{
 const s=base('Одинаково гладкий профиль — разная «зернистость»','ИДЕЯ МЕТОДА',true);
 const panels=[['intro_globularcluster.png','Шаровое скопление'],['intro_m32.png','M32'],['intro_m49.png','M49']];
 for(let i=0;i<3;i++){await img(s,panels[i][0],56+i*397,205,372,330,'cover');text(s,panels[i][1],56+i*397,550,372,45,29,C.white,true,'center');}
 takeaway(s,'Информация о расстоянии остаётся в пространственных флуктуациях.',614,true);
 credit(s,'Изображения: John Blakeslee, Science with HST–III, 2010, слайд 2 (фрагменты)',true);
 note(s,'Классическая наглядная иллюстрация: различная выраженность звёздной зернистости при гладком среднем профиле. Это разные реальные объекты, не строго контролируемый эксперимент с одной популяцией и одним телескопом. Источник: https://www.stecf.org/conferences/HST3/presentations/thu_s_12/blakeslee_hst3cut.pdf, slide2, John Blakeslee. Открытая лицензия презентации не найдена; сохранено авторство, используются фрагменты для научного объяснения. Первоисточник Tonry: https://ned.ipac.caltech.edu/level5/March02/Tonry/Tonry1.html.');
}
// 04 — first moments.
{
 const s=base('Флуктуирует число звёзд в элементе разрешения');
 await img(s,'intro_m32.png',57,196,425,405,'cover');
 text(s,'Игрушечная модель: N одинаковых звёзд',530,193,675,46,27,C.grey);
 text(s,'Средний поток:  ⟨F⟩ = N f',530,272,690,60,36,C.ink,true);
 text(s,'Дисперсия:  Var(F) = N f²',530,360,690,60,36,C.ink,true);
 text(s,'Флуктуационный поток:',530,455,675,45,28,C.grey);
 text(s,'f̄ = Var(F) / ⟨F⟩ = f',530,509,675,66,40,C.teal,true);
 takeaway(s,'SBF — статистика неразрешённых звёзд, а не просто шум детектора.');
 credit(s,'Изображение M32: John Blakeslee (2010), слайд 2, фрагмент');
 note(s,'Вывод для одинаковых независимых звёзд при пуассоновском числе N: средний поток Nf, дисперсия Nf². В реальных данных наблюдаемая дисперсия также содержит PSF-сглаживание, шум счёта фотонов, детекторный шум и посторонние источники. Поэтому нельзя взять необработанную дисперсию пикселей и назвать её SBF. Источник: Tonry, https://ned.ipac.caltech.edu/level5/March02/Tonry/Tonry1.html. Панель M32: Blakeslee2010 slide2.');
}
// 05 — distance dependence.
{
 const s=base('Дальше — больше звёзд в пикселе и слабее SBF','РАССТОЯНИЕ',true);
 await img(s,'jensen_m32.png',56,191,430,393,'cover');
 await img(s,'jensen_ngc7768.png',511,191,430,393,'cover');
 text(s,'M32 · 0,77 Мпк',56,592,430,42,29,C.white,true,'center');
 text(s,'NGC 7768 · 120 Мпк',511,592,430,42,29,C.white,true,'center');
 text(s,'⟨F⟩ ≈ const\n\nf̄ ∝ D⁻²',977,244,258,193,37,C.white,true);
 text(s,'При одной популяции\nи фиксированном\nугловом элементе',977,477,258,110,23,'#BCD0DC');
 credit(s,'Наблюдательная иллюстрация: Joseph B. Jensen, TMT Science Forum (2016), слайд 9',true);
 note(s,'Для одной поверхностной звёздной плотности N в фиксированном угловом элементе растёт как D², поток одной звезды падает как D⁻². Средняя поверхностная яркость сохраняется в евклидовом приближении, Var(F)/⟨F⟩ падает как D⁻². Это не сравнение временного шума и не космологическая формула. Две реальные галактики показывают эффект качественно, но различаются популяциями, разрешением и экспозицией; отношения SBF из этих изображений не вычисляются. Авторские расстояния из доклада Jensen, не текущая калибровка работы. Источник: https://conference.ipac.caltech.edu/tmtsf2016/system/media_files/binaries/44/original/20160526_Jensen_TMTSF2016.pdf?1467959213=, slide9.');
}
// 06 — stellar populations and colour.
{
 const s=base('Яркие звёзды получают больший вес','ЗВЁЗДНОЕ НАСЕЛЕНИЕ');
 await img(s,'intro_globularcluster.png',802,193,420,415,'cover');
 text(s,'Реальная популяция:',56,202,706,46,30,C.grey);
 text(s,'L̄ = Σ nᵢLᵢ² / Σ nᵢLᵢ',56,281,727,76,43,C.teal,true);
 text(s,'В ближнем ИК особенно важен\nвклад ярких красных звёзд.',56,400,712,89,31);
 text(s,'Цвет — индикатор популяции.\nОн может уточнять абсолютную M̄.',56,515,727,87,31);
 takeaway(s,'Цвет может уточнять калибровку; сама f̄ измеряется без цветового члена.');
 credit(s,'Изображение звёздного поля: John Blakeslee (2010), слайд 2, фрагмент');
 note(s,'Разные звёзды дают вторую/первую светимостную моменту. У квадрата L возникает большой вес ярких звёзд; это не средняя светимость звезды по числу. Абсолютная SBF-величина может зависеть от возраста, металличности и эволюционных фаз. Эмпирический цветовой член нужно проверять в данной полосе/выборке, а не добавлять автоматически. Научная основа: Tonry & Schneider1988; Jensen et al.2021, https://doi.org/10.3847/1538-4365/ac01e7.');
}
// 07 — measured residual.
{
 const s=base('Вычесть галактику — оставить флуктуации');
 await img(s,'ic2597_original.png',56,198,400,400,'contain');
 await img(s,'ic2597_residual.png',472,198,400,400,'contain');
 text(s,'IC 2597: исходный кадр',56,607,400,37,25,C.grey,false,'center');
 text(s,'Модель вычтена, источники закрыты',470,607,417,55,24,C.grey,false,'center');
 text(s,'Q = (I − M) / √M',911,244,316,122,34,C.teal,true);
 text(s,'I — кадр без фона\nM — гладкая модель',911,385,308,101,25);
 text(s,'Деление на √M\nубирает ожидаемое\nрадиальное изменение\nамплитуды.',911,492,308,140,25);
 credit(s,'Jensen et al. (2021), ApJS 255, 21, Fig. 1; CC BY 4.0 (фрагменты)');
 note(s,'Источник рисунка — HST/F110W, не наши JWST-изображения. Левая панель:127″ full field; правая: центральные63″, отмеченные квадратом слева. Это разные угловые масштабы. Модель гладкого профиля вычитают; звёзды переднего плана, шаровые скопления и фоновые галактики маскируют. Деление на √M соответствует связи дисперсии SBF со средней яркостью. Правый рисунок нормирован и замаскирован, но не демонстрирует нашу конкретную winsorization. https://doi.org/10.3847/1538-4365/ac01e7 ; https://openaccess.inaf.it/bitstream/20.500.12386/37029/1/Jensen_2021_ApJS_255_21.pdf PDFстр5, Fig1.');
}
// 08 — conceptually editable spectrum, explicitly not observed data.
{
 const s=base('FFT разделяет пространственные масштабы');
 const k=Array.from({length:61},(_,i)=>i/60*.5), e=k.map(x=>Math.exp(-Math.pow(x/.18,2)));
 nativeChart(s,'scatter',{position:{left:53,top:195,width:756,height:408},series:[
  {name:'SBF, сглаженный PSF',xValues:k,values:e,line:{fill:C.blue,width:3},marker:{symbol:'none'}},
  {name:'Белый шум',xValues:k,values:k.map(()=>.18),line:{fill:C.orange,width:3},marker:{symbol:'none'}},
  {name:'Суммарная модель',xValues:k,values:e.map(x=>x+.18),line:{fill:C.ink,width:4},marker:{symbol:'none'}}],
  scatterOptions:{style:'line'},hasLegend:true,legend:{position:'bottom',overlay:false,textStyle:{fontSize:19,fill:C.ink}},
  xAxis:axis('Пространственная частота k',0,.5,.1),yAxis:axis('Мощность, усл. ед.',0,1.25,.25)});
 text(s,'P(k) = P₀ E(k) + P₁',837,207,384,87,34,C.teal,true);
 text(s,'P₀ — амплитуда компоненты\nс формой PSF и маски\n\nP₁ — плоский фон\nидеальной шумовой модели',840,321,371,206,26);
 text(s,'P(k) ∝ ⟨|FFT(R)|²⟩',837,543,376,56,30,C.ink,true);
 takeaway(s,'Измеряем амплитуду спектра, а не высоту гистограммы пикселей.');
 credit(s,'Схема, не наблюдательные данные; идеализированный белый шум');
 note(s,'FFT — быстрое преобразование Фурье. Квадрат модуля даёт двумерный спектр мощности; затем усредняем по азимуту. В учебной схеме E(k)=exp[−(k/0.18)²], P0=1,P1=0.18; численные значения произвольные, наблюдательных точек здесь нет. PSF и маска входят в E(k); среднее кольца вычитается до FFT. В реальных drizzle/JWST данных шум коррелирован, простая модель не полна — это обсуждается на слайде19. Источник принципа: Tonry, https://ned.ipac.caltech.edu/level5/March02/Tonry/Tonry1.html; Jensen2021 https://doi.org/10.3847/1538-4365/ac01e7.');
}
// 09 — contaminating structure.
{
 const s=base('Не всякая неоднородность — это SBF','КОНТРОЛЬ ИЗМЕРЕНИЯ',true);
 await img(s,'intro_ngc1316.jpg',56,198,510,437,'cover');
 text(s,'NGC 1316: пыль и сложная структура',57,642,550,29,22,'#BCD0DC');
 text(s,'Пыль и остатки модели\nмогут дать лишнюю мощность.',616,211,605,101,32,C.white,true);
 text(s,'Яркие компактные источники\nнужно маскировать.',616,347,605,94,31,C.white);
 text(s,'Необнаруженные источники:\nP(SBF) = P₀ − Pᵣ',616,485,605,105,34,'#8DD8D2',true);
 credit(s,'NGC 1316: NASA, ESA, and The Hubble Heritage Team (STScI/AURA)',true);
 note(s,'NGC1316 — контрпример для объяснения пыли, в нашей выборке14 галактик её нет. Pr — остаточная дисперсия от неразрешённых/немаскированных шаровых скоплений и фоновых галактик, а не поправка на PSF. Изображение https://esahubble.org/images/opo0511a/ CC BY4.0. Метод: Jensen2021 https://doi.org/10.3847/1538-4365/ac01e7. После вычитания Pr нужно получить положительный PSBF, перевести его в корректные фотометрические единицы.');
}
// 10 — calibrated distance, no invented example.
{
 const s=base('От мощности — к модулю расстояния','ЗАМЫКАЕМ МЕТОД');
 text(s,'1  Измерение',56,214,332,50,30,C.blue,true);
 text(s,'m̄ = −2,5 log₁₀ f̄ + ZP',56,298,544,85,39,C.ink,true);
 text(s,'Нормировка мощности,\nединицы, фотометрия, поглощение',56,404,548,88,27,C.grey);
 text(s,'2  Калибровка',699,214,490,50,30,C.orange,true);
 text(s,'M̄ = a  или  a + b(C − C₀)',699,298,534,86,35,C.ink,true);
 text(s,'Внешние расстояния TRGB\nзадают абсолютный нуль-пункт.',699,404,499,86,27,C.grey);
 box(s,56,543,1168,112,C.pale);
 text(s,'μ = m̄₀ − M̄',84,573,477,62,43,C.teal,true);
 text(s,'μ = 5 log₁₀ D [Мпк] + 25',590,581,610,53,35,C.ink,true);
 note(s,'Черта сверху обозначает флуктуационную величину, индекс0 — поправку на foreground extinction. ZP и нормировка переводят амплитуду в поток, соответствующий системе звёздных величин. Для калибраторов Mbar=mbar0−muTRGB; для новой галактики Mbar предсказывается калибровкой. TRGB — вершина ветви красных гигантов. Калибровка без цвета всё равно является моделью: постоянный абсолютный SBF нуль-пункт. '+dataNotes);
}
// 11 — common experimental design.
{
 const s=base('Наш эксперимент: 14 галактик, две полосы','JWST / NIRCAM',true);
 text(s,'3 Fornax',56,191,350,52,34,'#ECAA72',true);text(s,'9 Virgo-регион',454,191,387,52,34,'#79BEE7',true);text(s,'2 другие',886,191,338,52,34,'#C9B6E0',true);
 const gs=['1380','4486','3379'];
 for(let i=0;i<3;i++){await img(s,`resid_ngc${gs[i]}_f150w.png`,56+i*397,267,370,305,'contain');text(s,`NGC ${gs[i]}`,56+i*397,581,370,36,27,C.white,true,'center');}
 takeaway(s,'GO-3055 · F090W + F150W · индивидуальные TRGB · без ручных исключений',628,true);
 note(s,'Все14 E/S0 включены. Окружение Virgo здесь означает широкий регион: не всеобъекты наодном расстоянии. Изображения — текущие F150W нормированные рабочие остатки с масками и кольцами, а не исходные SCI. TRGB PaperIV, thin-slice individual distances. Для сравнения проверялись thick slices и cluster means, но основной результат использует individual distances. '+dataNotes);
}
// 12 — visual paired residuals and exact processing.
{
 const s=base('Одинаковые области — одинаковая обработка','РАБОЧИЕ ОСТАТКИ',true);
 for(let j=0;j<2;j++){
  text(s,j===0?'F150W':'F090W',56,236+j*206,143,48,28,j===0?'#79BEE7':'#ECAA72',true);
  for(let i=0;i<3;i++)await img(s,`resid_ngc${['1380','3379','4486'][i]}_${j===0?'f150w':'f090w'}.png`,202+i*244,193+j*214,215,215,'contain');
 }
 for(let i=0;i<3;i++)text(s,'NGC '+['1380','3379','4486'][i],202+i*244,621,215,35,24,C.white,true,'center');
 text(s,'Кольца\n8,2–16,4″\n16,4–32,8″',955,203,267,142,31,C.white,true);
 text(s,'Винзорирование\n±3,5σ по всему\nпригодному полю\nпосле нормировки,\nдо выбора колец',955,365,267,200,26,'#D9E7ED');
 text(s,'PSF: 129 × 129 пикс.',955,587,267,66,26,'#D9E7ED');
 credit(s,'Чёрное — маски; голубая / оранжевая / красная окружности: 8,2″ / 16,4″ / 32,8″',true);
 note(s,'Винзорирование: экстремальные значения заменяются порогом, а не исключаются из маски. Порог задаётся по всему нормированному SBF-support, не отдельно для каждого кольца. Среднее в каждом кольце вычитается перед FFT. Радиусы фиксированы угловые; физические области различаются с расстоянием. Отображения нормированы отдельно для наглядности, нельзя судить по контрасту плиток о численной амплитуде SBF. PSF stamp129, пятьвариантов,64реализации накаждый E. Все исходные изображения сохраняются неизменными. '+dataNotes);
}

// 13–14: native, editable calibration with both horizontal and vertical errors.
function calibration(s,rows,band) {
 const is150=band==='F150W';
 const xkey='color_F090W_F150W',ykey=is150?'Mbar_F150W':'Mbar_F090W',ex=is150?'sigma_color_total_mag':'sigma_color_adopted_mag',ey=is150?'sigma_Mbar_internal':'sigma_Mbar_F090W';
 const line=x=>is150?-3.208:-1.9617+1.8890*(x-.5703);
 const scatter=is150?.081:.0489,series=[];
 // Separate XY series represent the exact saved ±sigma error segments.
 for(const r of rows){const x=+r[xkey],y=+r[ykey],color=envColor(r.environment);
  series.push({name:r.galaxy+' σ цвета',xValues:[x-r[ex]*1,x+r[ex]*1],values:[y,y],line:{fill:color,width:1.5},marker:{symbol:'none'}});
  series.push({name:r.galaxy+' σ M',xValues:[x,x],values:[y-r[ey]*1,y+r[ey]*1],line:{fill:color,width:1.5},marker:{symbol:'none'}});
 }
 for(const delta of [-scatter,scatter])series.push({name:'Граница ±σint',xValues:[.495,.662],values:[line(.495)+delta,line(.662)+delta],line:{fill:'#A6ADB2',width:2,style:'dashed'},marker:{symbol:'none'}});
 series.push({name:'Принятая калибровка',xValues:[.495,.662],values:[line(.495),line(.662)],line:{fill:C.ink,width:3.4},marker:{symbol:'none'}});
 const labelAnchors=is150?{}:{'NGC 1399':[.558,-1.835],'NGC 3379':[.550,-1.880],'NGC 4552':[.587,-1.870],'NGC 4374':[.538,-1.939],'NGC 1404':[.550,-1.987],'NGC 4621':[.582,-2.067]};
 for(const r of rows){
  const anchor=labelAnchors[r.galaxy], color=envColor(r.environment);
  const dl={idx:0,text:r.galaxy.replace('NGC ',''),showValue:false,textStyle:{fontSize:17,fill:color,typeface:family}};
  series.push({name:r.galaxy,xValues:[+r[xkey]],values:[+r[ykey]],line:{fill:'none',width:0},fill:color,marker:{symbol:'circle',size:9},...(anchor?{}:{dataLabelOverrides:[dl]})});
  if(anchor){
   series.push({name:'Выноска '+r.galaxy,xValues:[+r[xkey],anchor[0]],values:[+r[ykey],anchor[1]],line:{fill:color,width:.6},marker:{symbol:'none'}});
   series.push({name:'Подпись '+r.galaxy,xValues:[anchor[0]],values:[anchor[1]],fill:C.white,line:{fill:'none',width:0},marker:{symbol:'circle',size:2},dataLabelOverrides:[dl]});
  }
 }
 nativeChart(s,'scatter',{position:{left:43,top:192,width:866,height:399},series,scatterOptions:{style:'lineWithMarkers'},hasLegend:false,xAxis:axis('Цвет (F090W − F150W)₀ [mag]',.49,.675,.04),yAxis:axis(`M̄${is150?'₁₅₀':'₀₉₀'},₀ [mag]`,is150?-3.41:-2.17,is150?-3.0:-1.70,.1)});
 envLegend(s,68,606);
 text(s,'Серые линии: ±σint, не ошибка калибровки',56,649,831,29,22,C.grey);
}
{
 const s=base('F150W: цвет не улучшает прогноз расстояния','РЕЗУЛЬТАТЫ'); calibration(s,cal150,'F150W');
 text(s,'M̄₁₅₀,₀ = −3,208',936,219,301,89,35,C.blue,true);
 text(s,'±0,024 mag — стат.\n±0,051 mag — общ.',936,319,288,106,26);
 text(s,'LOO RMS\n0,0925 → 0,0981 mag',936,475,297,103,28,C.ink,true);
 text(s,'Константа → линейная',936,589,294,68,23,C.grey);
 note(s,'Все14 калибраторов. Принята постоянная абсолютная SBF. Линейная модель: b=.2315, bootstrap1sigmaequivalent interval[−.2977,.7217], улучшения не требуется. AICc линейной хуже на3.14. Здесь пунктир показывает ±.081 fitted extra scatter, не доверительную полосу средней линии и не predictiveerror конкретного расстояния. В этой презентации ось M растёт вверх (ярче — вниз), поэтому положительный наклон F090W на следующем слайде идёт вверх. Горизонтальные ошибки — сохранённые color sigma, с оговорками о коррелированных пикселях. Общаяошибка нульпункта .051, ане .047 только TRGB. НеутверждаемуниверсальнуюнезависимостьF150Wотцвета. SourceCSV '+A+'go3055_calibration_table.csv. '+dataNotes);
}
{
 const s=base('F090W: цветовая калибровка полезна','РЕЗУЛЬТАТЫ'); calibration(s,cal090,'F090W');
 text(s,'Наклон\nb = 1,889 ± 0,442',936,208,301,125,33,C.orange,true);
 text(s,'a = −1,9617 mag\nC₀ = 0,5703 mag',936,328,292,84,26,C.grey);
 text(s,'LOO RMS [mag]\n0,0992 → 0,0684',936,438,292,103,27,C.ink,true);
 text(s,'Константа → линейная\n\nΔAICc = −9,15',936,541,286,112,25,C.grey);
 note(s,'Калибровка Mbar090,0=−1.9617+1.8890(C−.5703). berror=.4424bootstrap, intercepterror=.0157. Fittedextrascatter=.0489mag, показан пунктиром ±sigmaint. Серые границы не являются σmu. ПолныйвнутреннийLOORMS .0684маг vs.0992constant. МеньшийAICcлучше. Все14включены, NGC4649неснят. Цветовойэффектэмпирический, единственныйфизическиймеханизмнеустановлен. SourceCSV '+A+'go3055_article_measurements_f090w.csv. '+dataNotes);
}
// 15 — same galaxy sample prevents a sample-selection-only explanation.
{
 const s=base('Проверка на одних и тех же восьми галактиках','СРАВНЕНИЕ С ЛИТЕРАТУРОЙ');
 nativeChart(s,'bar',{position:{left:72,top:194,width:1137,height:388},categories:['F150W · наша работа','F110W · Jensen, Paper III'],series:[{name:'Без цвета',values:[.1014,.1114],valuesFormatCode:'0.0000',fill:'#9EB0BA',dataLabelOverrides:[.1014,.1114].map((v,idx)=>({idx,text:nf(v,4),position:'outEnd',showValue:false}))},{name:'Линейная по цвету',values:[.1103,.0465],valuesFormatCode:'0.0000',fill:C.teal,dataLabelOverrides:[.1103,.0465].map((v,idx)=>({idx,text:nf(v,4),position:'outEnd',showValue:false}))}],barOptions:{direction:'column',grouping:'clustered',gapWidth:140},hasLegend:true,legend:{position:'bottom',overlay:false,textStyle:{fontSize:24,fill:C.ink}},xAxis:{textStyle:{fontSize:25,fill:C.ink},majorGridlines:null},yAxis:{...axis('LOO RMS [mag]',0,.13,.02),numberFormatCode:'0.00'},dataLabels:{showValue:true,position:'outEnd',textStyle:{fontSize:26,fill:C.ink,bold:true}}});
 takeaway(s,'Различие цветового эффекта не объясняется только составом выборки.');
 credit(s,'Те же 8 объектов · F150W: цвет F090W − F150W; F110W: цвет g − z');
 note(s,'Сравнение F150W с JensenPaperIII F110W на одинаковых восьми галактиках с оптическим g−z как цветом. Нельзя сопоставлять только наклоны приразныхцветах. Изshort: F150constant/linearLOORMs=.1014/.1103;F110=.1114/.0465. Общийсписокобъектовснижаетоднуисточникасмешения, норазныеполосы,данныеипайплайныостаются. Не доказательство одного конкретного механизма. Sources: '+A+'go3055_same8_f150w_vs_paper3_f110w.csv; '+A+'jensen_paper3_common8_color_test.csv. '+dataNotes);
}
// 16 — distinguish measurement, population residual and full distance error.
{
 const s=base('Ошибка измерения — ещё не ошибка расстояния','БЮДЖЕТ ПОГРЕШНОСТЕЙ');
 const m150=median(cal150.map(r=>+r.sigma_mbar_internal));
 const m090=median(cal090.map(r=>+r.sigma_mbar_internal));
 nativeChart(s,'bar',{position:{left:56,top:199,width:1168,height:355},categories:['Измерение m̄','Внутренняя σ(μ)','С общей шкалой σ(μ)'],series:[{name:'F150W',values:[m150,.0865,.0984],valuesFormatCode:'0.000',fill:C.blue,dataLabelOverrides:[m150,.0865,.0984].map((v,idx)=>({idx,text:nf(v,3),position:'outEnd',showValue:false}))},{name:'F090W',values:[m090,.0587,.0752],valuesFormatCode:'0.000',fill:C.orange,dataLabelOverrides:[m090,.0587,.0752].map((v,idx)=>({idx,text:nf(v,3),position:'outEnd',showValue:false}))}],barOptions:{direction:'column',grouping:'clustered',gapWidth:110},hasLegend:true,legend:{position:'bottom',overlay:false,textStyle:{fontSize:24,fill:C.ink}},xAxis:{textStyle:{fontSize:24,fill:C.ink},majorGridlines:null},yAxis:{...axis('Медианная σ [mag]',0,.115,.02),numberFormatCode:'0.00'},dataLabels:{showValue:true,position:'outEnd',textStyle:{fontSize:24,fill:C.ink}}});
 text(s,'К измерению добавляются цвет, поглощение, разброс и ошибка калибровки.',56,579,1155,46,28,C.ink,true);
 text(s,'Общая шкала TRGB: 0,047 mag — коррелированный сдвиг всех расстояний.',56,637,1157,49,26,C.grey);
 note(s,'Это не складываемые столбцы и неstackedvariance: каждыйстолбец — медиана соответствующей полнойσ по14объектам. Первый — σmbarinternal (включаяforeground) изmeasurementtables. Средний — полнаявнутренняяpredictiveσmu. Последний включаетобщуюTRGB.047magквадратично дляоднойгалактики. В схематической формуле независимые компонентыизмерения следует братьбезповторногоforeground; вцветноймоделиучтёнсовместныйforegroundeffectнаmbarиC. σint — fitted residual extra scatter, не доказанная чисто популяционная дисперсия. Общий нульпунктнепревращаетсяв14независимыхошибок. Bootparametersnotaddagain ontopcalibrationprediction. Медианы компонентов не обязаныквадратичноскладыватьсявмедиануtotal. '+dataNotes);
}
// 17 — internal leave-one-out validation in actual Mpc, saved values.
{
 const s=base('Каждое расстояние проверено без обучения на нём','ВНУТРЕННЯЯ ПРОВЕРКА');
 for(let b=0;b<2;b++){
  const band=b?'f090w':'f150w'; const equality=Array.from({length:240},(_,i)=>9.05+i*12.9/239);
  const series=[{name:'Равенство расстояний',xValues:equality,values:equality,fill:'#7E8B95',line:{fill:'#7E8B95',width:2},marker:{symbol:'circle',size:2}}];
  for(const env of ['Virgo','Fornax','Other']){const selected=dist.filter(r=>r.method==='this_work_'+band && r.environment===env); series.push({name:env==='Other'?'Другие':env,xValues:selected.map(r=>+dist.find(q=>q.galaxy===r.galaxy&&q.method==='trgb_paper4').distance_mpc),values:selected.map(r=>+r.distance_mpc),fill:envColor(env),line:{fill:'none',width:0},marker:{symbol:envMarker(env),size:9}});}
  nativeChart(s,'scatter',{position:{left:49+b*602,top:226,width:571,height:363},series,scatterOptions:{style:'lineWithMarkers'},hasLegend:false,xAxis:{...axis('D TRGB [Мпк]',9,22,4),numberFormatCode:'0'},yAxis:{...axis('D SBF [Мпк]',9,22,4),numberFormatCode:'0'}});
  text(s,b?'F090W · с цветом':'F150W · без цвета',58+b*602,191,570,41,29,b?C.orange:C.blue,true,'center');
 }
 envLegend(s,65,603);
 text(s,'13 калибраторов → 1 прогноз → повторить 14 раз',56,652,1157,34,28,C.teal,true);
 note(s,'Каждая SBFточка — LOO (leave-one-out): фитна13,прогноз14й,повторить. Именнонеfull-samplefitteddistances. Оси Мпк, линия D_SBF=D_TRGB. Дляразборчивостиσпоказанынатаблицеследующегослайда, аневэтомoverview; этоявносказановдокладе. Количество14/14подтвержденоsourceCSV. RMScases0.0925/0.0684mag, анеМпк. ВнутренняякроссвалидациякалибраторовнеявляетсявнешнейвыборкойинеудаляетобщуюшкалуTRGB. '+A+'go3055_final_distances_error_components.csv. '+dataNotes);
}
// 18 — editable results table, no screenshot.
{
 const s=base('Полученные расстояния и полные σ','РЕЗУЛЬТАТЫ · Мпк');
 const names=cal150.map(r=>r.galaxy);
 const vals=[['Галактика','TRGB IV','SBF F150W','SBF F090W'],...names.map(g=>[g,...['trgb_paper4','this_work_f150w','this_work_f090w'].map(m=>{const r=dist.find(r=>r.galaxy===g&&r.method===m);return nf(r.distance_mpc,2)+' ± '+nf(r.sigma_distance_total_mpc,2);})])];
 const t=s.tables.add({rows:15,columns:4,left:85,top:190,width:1110,height:447,columnWidths:[258,284,284,284],values:vals});
 t.borders.assign({fill:'none',width:0});
 t.cells.block({row:0,column:0,rowCount:15,columnCount:4}).assign({margins:{top:0,bottom:0,left:10,right:10},anchor:'center'});
 for(let r=0;r<15;r++){
  t.rows[r].height=r===0?35:29.4;
  for(let c=0;c<4;c++){const cell=t.getCell(r,c);cell.fill=r===0?C.navy:r%2?C.pale:C.white;cell.text.style={typeface:family,fontSize:r===0?25:24,color:r===0?C.white:c===2?C.blue:c===3?C.orange:C.ink,bold:r===0,alignment:c===0?'left':'center',verticalAlignment:'middle',insets:{top:1,bottom:1,left:10,right:10}};}
 }
 text(s,'SBF: прогнозы LOO. Ошибки включают общую шкалу TRGB; это не независимые сдвиги.',85,650,1110,39,23,C.grey);
 note(s,'Все14строк: Table4короткойстатьи, колонкиTRGBIV,F150W,F090W; Jensenнепоказандлячитаемостивтаблиценадокладе, сравнениеF110содержалосьна15мслайде. Использованыdistance_mpcисимметричныеsigma_distance_total_mpcизfullcomponentsCSV, анепреобразованнаяокруглённаяму. SigmaD≈ln10/5 D sigmaMu. CommonTRGBполнаяабсолютная шкаласодержитсявобоихSBFитRGB, приразностиэтихрасстоянийобщаякомпонентакоррелированаиможетсокращаться. '+A+'go3055_final_distances_error_components.csv. '+dataNotes);
}
// 19 — actual saved spectrum and honest scope.
{
 const s=base('Точность ограничивают систематики, а не только фотометрия','ОГРАНИЧЕНИЯ');
 const k=power.map(r=>+r.k),pv=power.map(r=>+r.Pk),model=power.map(r=>+fit.P0*r.E_median+ +fit.P1);
 nativeChart(s,'scatter',{position:{left:54,top:211,width:684,height:340},series:[{name:'Измеренный P(k)',xValues:k,values:pv,fill:C.ink,line:{fill:'none',width:0},marker:{symbol:'circle',size:7}},{name:'P₀E(k) + P₁',xValues:k,values:model,line:{fill:C.orange,width:3},marker:{symbol:'none'}}],scatterOptions:{style:'lineWithMarkers'},hasLegend:true,legend:{position:'bottom',overlay:false,textStyle:{fontSize:21,fill:C.ink}},xAxis:{...axis('k [пикс.⁻¹]',.04,.25,.05),numberFormatCode:'0.00'},yAxis:{...axis('P(k)',0,.65,.15),numberFormatCode:'0.00'}});
 text(s,'NGC 1380 · F150W · внутреннее кольцо',77,562,644,37,23,C.grey);
 text(s,'Медианная приведённая χ²:\n19,94 (F150W) / 4,48 (F090W)',787,211,426,116,28,C.ink,true);
 text(s,'Нужна проверка реальной PSF\nи ковариации спектрального шума.',787,367,426,96,28);
 text(s,'σint может содержать\nнеучтённую систематику.',787,505,426,90,29,C.teal,true);
 takeaway(s,'Следующий необходимый тест — независимая выборка галактик.');
 note(s,'НастоящийсохранённыйспектрNGC1380F150W,inner,normalized_full_3p5,kmin.04,kmax.25. Линия дляиллюстрацииP0median*Emedian+P1median: она не заменяетиндивидуальныеPSFfits, медианапроизведенийнеобязанаравнятьсяпроизведениюмедиан. НаoverviewнепоказаныσPkчтобыизбежатьутверждениянезависимыхbins; ихкорреляциякакразвопрос. Medianχ²nu19.94/4.48 — повсейвыборке,неχ²этогоодногокольца. P1вF150Wотрицателенво всехringfits: феноменологическийконтинуумнефизическиотрицательныйшум. N(k)коррелируетсE(k), этоттестнерешилпроблему. PSF129/257tests — sensitivityнеGaussianσ. ЭмпирическойзвёзднойPSFпроверкинет. '+spectrumPath+'power_spectra.csv and fit_summary.csv. '+dataNotes);
}
// 20 — conclusion, distinct validation and prospective claim.
{
 const s=base('Что установлено в этой выборке','ИТОГ');
 box(s,56,201,563,322,C.pale);box(s,653,201,571,322,'#F7EFE8');
 text(s,'F150W',86,231,490,51,38,C.blue,true);
 text(s,'Достаточна калибровка\nбез цветового члена.',86,303,486,111,34,C.ink,true);
 text(s,'LOO RMS = 0,0925 mag',86,442,496,49,30,C.blue);
 text(s,'F090W',684,231,510,51,38,C.orange,true);
 text(s,'Цветовой член улучшает\nвнутренний прогноз.',684,303,514,111,34,C.ink,true);
 text(s,'LOO RMS = 0,0684 mag',684,442,509,49,30,C.orange);
 text(s,'14 галактик · единая обработка · ни одного ручного исключения',56,559,1155,53,30,C.ink,true);
 text(s,'Универсальность калибровки и внешняя точность ещё требуют проверки.',56,630,1156,48,27,C.grey);
 note(s,'Формулировкаограниченаэтимнабором14E/S0иэтойгеометрией/пайплайном. Неназыватьотсутствиестатистическойнеобходимостицветаотсутствиемфизическойзависимостивообще. Называть0.0925/0.0684эмпирическимLOORMSвmag, анеполнойσсистематикиилинезависимойвнешнейточностью. РаботавоспроизводитреализациюSBFвJWSTдвухполосах,носпектральныйшум/PSFоставляютнеопределённости. '+dataNotes);
}

const speakerNotes=JSON.parse(await fs.readFile(path.join(BUILD,'notes.json'),'utf8'));
if(speakerNotes.length!==20)throw new Error('Expected 20 speaker notes.');
for(let i=0;i<20;i++)P.slides.items[i].speakerNotes.textFrame.setText(speakerNotes[i].replaceAll('Пунктир','Серые линии'));
await fs.mkdir(path.join(BUILD,'previews'),{recursive:true});
await fs.writeFile(path.join(BUILD,'slide_contents.json'),JSON.stringify(slideInfo,null,2));
await fs.writeFile(path.join(BUILD,'presentation.json'),JSON.stringify(P.toProto()));
const candidate=path.join(BUILD,'candidate.pptx');
await (await PresentationFile.exportPptx(P)).save(candidate);
console.log('Exported candidate',candidate);
for(let i=0;i<P.slides.items.length;i++){
 const slide=P.slides.items[i],name=String(i+1).padStart(2,'0');
 const png=await P.export({slide,format:'png',scale:1.25});
 await fs.writeFile(path.join(BUILD,'previews',name+'.png'),new Uint8Array(await png.arrayBuffer()));
 const lay=await slide.export({format:'layout'});await fs.writeFile(path.join(BUILD,'previews',name+'.layout.json'),await lay.text());
 console.log('Rendered',name);
}
if(process.argv.includes('--finalize')){
 const finalName=process.env.DECK_FILENAME??'SBF_JWST_RU_v3.pptx';
 const result=await finalizePresentation({workspaceDir:WORK,candidatePath:candidate,finalPath:path.join(WORK,'output',finalName),pythonExecutable:path.join(RUNTIME,'python/bin/python'),integrityValidatorPath:path.join(SKILL,'container_tools/inspect_presentation_package_integrity.py'),layoutValidatorPath:path.join(SKILL,'container_tools/inspect_presentation_layout_geometry.py'),layoutArgs:['--expected-slide-size-emu','12192000,6858000','--validate-bullet-geometry','--validate-heading-fit','--require-native-table-slide','18'],explicitTotalSlideCount:20,requiredNativeTableOwnerSlides:[18],requiredNativeChartOwnerSlides:[8,13,14,15,16,17,19],materializeLiteralChartWorkbooks:true,fontPolicy:{basis:'design',families:[family]},verifyArtifactToolImport:true,receiptPath:path.join(BUILD,finalName+'.validation.json')});
 console.log(JSON.stringify(result,null,2));
}
