import fs from 'node:fs/promises';
import path from 'node:path';
import {createRequire} from 'node:module';
import {fileURLToPath} from 'node:url';
const RUNTIME='/Users/zuha/.cache/codex-runtimes/codex-primary-runtime/dependencies';
const SKILL='/Users/zuha/.codex/plugins/cache/openai-primary-runtime/presentations/26.905.11957/skills/presentations';
process.env.RUNTIME_NODE_MODULES=path.join(RUNTIME,'node/node_modules');
const require=createRequire(path.join(process.env.RUNTIME_NODE_MODULES,'package.json'));
const sharp=require('sharp');
const {Presentation,PresentationFile}=await import(require.resolve('@oai/artifact-tool'));
const {finalizePresentation}=await import(path.join(SKILL,'container_tools/artifact_tool_utils.mjs'));
const BUILD=path.dirname(fileURLToPath(import.meta.url));
const WORK=path.dirname(BUILD), ASSETS=path.join(BUILD,'assets');
const ROOT=path.resolve(WORK,'../../../..');
const FONT='Arial';
// Light text and transparent light equations remain readable after changing the background.
const C={blue:'#BEC4FF',black:'#F2F2F5',white:'#171923',head:'#30364E',body:'#252A3B',grey:'#D3D6E3'};
const P=Presentation.create({slideSize:{width:1280,height:720}});
const manifest=JSON.parse(await fs.readFile(path.join(ASSETS,'sources.json'),'utf8'));
const slideNotes=[];

// Only extract complete published panels. Pixel values, masks, axes and fits are unchanged.
async function crop(name,source,rect){
 const m=await sharp(path.join(ASSETS,source+'.png')).metadata();
 const [x,y,w,h]=rect;
 const region={left:Math.round(x*m.width),top:Math.round(y*m.height),width:Math.round(w*m.width),height:Math.round(h*m.height)};
 await sharp(path.join(ASSETS,source+'.png')).extract(region).png().toFile(path.join(ASSETS,name+'.png'));
 manifest.push({asset:name+'.png',source:source+'.png',operation:'Unaltered figure-panel crop',region});
}
for(const band of ['150']){
 await crop('ngc1404_'+band,'residual'+band,[.522,.086,.203,.220]);
 await crop('ngc1399_'+band,'residual'+band,[.279,.086,.204,.220]);
 await crop('ngc4374_'+band,'residual'+band,[.279,.306,.204,.220]);
}
await crop('hist150','hist1380',[0,.084,1,.444]);
await crop('pk_inner','pk150',[0,.105,.496,.870]);
await crop('psf_growth','psf150',[0,0,.322,.925]);
// Keep the original panel data and y ticks; repeat its shared x-axis label below.
await crop('same8_150_gz','same8',[.522,.371,.475,.253]);
await crop('same8_110_gz','same8',[.522,.632,.475,.292]);
await crop('same8_gz_axis','same8',[.522,.878,.475,.046]);

function text(s,value,x,y,w,h,size=28,color=C.black,align='left'){
 const t=s.shapes.add({name:value.slice(0,70),geometry:'textbox',position:{left:x,top:y,width:w,height:h},fill:'none',line:{fill:'none',width:0}});
 t.text=value;t.text.style={typeface:FONT,fontSize:size,color,alignment:align,verticalAlignment:'top',autoFit:'none',wrap:'square',insets:{top:0,bottom:0,left:0,right:0}};return t;
}
function rect(s,x,y,w,h,fill){return s.shapes.add({geometry:'rect',position:{left:x,top:y,width:w,height:h},fill,line:{fill:'none',width:0}});}
function rule(s,x,y,w){rect(s,x,y,w,1.5,C.black);}
function base(title){const s=P.slides.add();s.background.fill=C.white;text(s,title,24,24,1232,64,39,C.blue);text(s,P.slides.items.length+' / 20',1170,691,82,22,17,C.black,'right');return s;}
function block(s,title,body,x=30,y=533,w=1220,h=124,size=27){rect(s,x,y,w,41,C.head);rect(s,x,y+41,w,h-41,C.body);text(s,title,x+13,y+5,w-26,37,29,C.blue);text(s,body,x+13,y+51,w-26,h-53,size);}
function bullet(s,value,x,y,w,h=90,size=28){text(s,'•',x,y,25,40,size+3,C.blue);text(s,value,x+34,y,w-34,h,size);}
async function image(s,name,x,y,w,h,alt=''){
 const p=path.join(ASSETS,name+'.png'),meta=await sharp(p).metadata();
 const scale=Math.min(w/meta.width,h/meta.height),iw=meta.width*scale,ih=meta.height*scale;
 s.images.add({blob:new Uint8Array(await fs.readFile(p)),contentType:'image/png',position:{left:x+(w-iw)/2,top:y+(h-ih)/2,width:iw,height:ih},fit:'contain',alt:alt||name});
}
async function eq(s,name,x,y,w,h,alt){await image(s,'math/'+name,x,y,w,h,alt);}
function note(s,body,sources=[]){const n=P.slides.items.length;const full=body+'\n\nИсточники: '+sources.join('; ')+'. Все научные графики и изображения взяты из действующих черновиков статьи. Курс: только оформление, не результаты. Статья и научный пайплайн не изменялись.';s.speakerNotes.textFrame.setText(full);slideNotes.push({slide:n,body:full});}
const short='go3055_jwst_sbf_article_short_humanized.tex';
const long='go3055_jwst_sbf_article_draft_humanized.tex';
function source(asset){return 'materials/pasa/figures/'+manifest.find(r=>r.asset===asset+'.png').source.split('/').at(-1);}

// 1–10: a self-contained introduction, with notation explained where it appears.
{
 const s=base('');
 text(s,'Флуктуации поверхностной яркости\nкак индикатор расстояния',90,153,1100,124,45,C.blue,'center');
 text(s,'Калибровка JWST/NIRCam F150W',90,306,1100,46,31,C.black,'center');
 text(s,'И. А. Буканов',120,421,1040,45,29,C.black,'center');
 text(s,'МГУ имени М. В. Ломоносова\nФакультет космических исследований',120,482,1040,80,26,C.black,'center');
 text(s,'2026',120,597,1040,40,26,C.black,'center');
 note(s,'Первые десять слайдов вводят метод для астрономов, не работающих с SBF. Далее — текущие результаты по двум фильтрам. В оформлении используется бело-синяя структура презентации к курсовой.',[short,long,'texts/course_work/sbf_presentation.pdf']);
}
{
 const s=base('Что измеряет SBF и зачем это нужно');
 bullet(s,'Отдельные звёзды не разрешены,\nно их свет не образует идеально\nгладкое изображение.',40,134,675,126,29);
 bullet(s,'SBF измеряет пространственные\nфлуктуации звёздного света.',40,286,660,100,29);
 bullet(s,'Их видимая амплитуда позволяет\nоценить расстояние до галактики.',40,406,660,98,29);
 await image(s,'ngc1404_150',744,107,475,421,'NGC 1404, F150W: неизменённая панель рабочих остатков из статьи');
 text(s,'Рабочий остаток, F150W',735,537,495,35,24,C.grey,'center');
 block(s,'Область применения','В этой работе — ранние галактики E/S0 и независимая от красного смещения шкала расстояний.',30,580,1220,97,25);
 note(s,'SBF — surface brightness fluctuations, флуктуации поверхностной яркости. Это пространственная статистика неразрешённых звёзд, не временная переменность. На иллюстрации уже вычтен гладкий профиль галактики; чёрные участки исключены из измерения. Это один наглядный пример, не критерий отбора калибраторов.',[short,source('residual150')]);
}
{
 const s=base('Почему флуктуации несут информацию о расстоянии');
 text(s,'Пуассоновское число звёзд со средним N; поток каждой — f',42,124,1195,43,29);
 await eq(s,'toy',132,190,1016,91,'Средний поток Nf; дисперсия Nf² для пуассоновского числа звёзд');
 await eq(s,'definition',87,324,496,125,'Флуктуационный поток равен дисперсии звёздного света, делённой на средний поток');
 await eq(s,'fluxdistance',744,343,374,79,'При неизменной популяции флуктуационный поток пропорционален обратному квадрату расстояния');
 text(s,'Дисперсия / средний поток',81,470,507,39,27,C.black,'center');
 text(s,'Дальше — слабее флуктуации',656,470,548,39,27,C.black,'center');
 block(s,'Что предстоит отделить в реальном кадре','PSF, инструментальный шум и посторонние источники тоже меняют\nнаблюдаемую дисперсию.',30,546,1220,128,26);
 note(s,'Игрушечный вывод: независимое пуассоновское число одинаковых звёзд даёт E(F)=Nf, Var(F)=Nf², поэтому Var(F)/E(F)=f. При одной популяции и фиксированном угловом элементе в близкой Вселенной N растёт как D², f падает как D⁻². Для реальной функции светимости флуктуационная светимость есть отношение второй и первой моментов, поэтому нужна калибровка населения. Нельзя подставлять необработанную дисперсию CCD напрямую.',[short+' Introduction',long+' Introduction']);
}
{
 const s=base('От изображения галактики к рабочему остатку');
 await image(s,'ngc1404_150',52,103,583,468,'NGC 1404, F150W');
 await eq(s,'normalise',746,123,371,111,'Q=(I−M)/sqrt(M)');
 text(s,'I — кадр без фона\nM — гладкая модель',717,280,511,92,28);
 text(s,'Деление на √M снимает\nосновную зависимость\nдисперсии от местной\nяркости галактики.',717,397,511,157,28);
 block(s,'Геометрия измерения','Два кольца: 8,2–16,4″ и 16,4–32,8″. Чёрным показаны исключённые области.',30,586,1220,88,26);
 note(s,'Панели взяты из двух полных монтажей статьи, без изменения контраста, шума или масок. Исходно вычитаются фон и гладкая изофотная модель, маскируются компактные источники и дефектные пиксели. На показанных Fourier inputs уже выполнены нормировка, винзорирование, выделение колец и вычитание среднего каждого кольца. Кольца фиксированы в угловых, а не физических единицах. Голубой, оранжевый и красный круги:8.2,16.4,32.8arcsec.',[long+' Data and reduction',source('residual150'),source('residual090')]);
}
{
 const s=base('Экстремальные пиксели: винзорирование');
 text(s,'Единый порог 3,5σ по всей пригодной нормированной области',39,102,1210,43,28);
 await image(s,'hist150',36,156,1208,394,'NGC 1380: исходная верхняя панель распределения нормированных пикселей F150W');
 block(s,'Что именно делает обработка','Значения за порогом заменяются граничными. Это не удаление пикселей;\nформу распределения мы не подгоняем к гауссовой.',30,552,1220,130,26);
 note(s,'Использована только верхняя панель рисунка NGC1380, F150W. Медиана и масштаб оцениваются по всей конечной каталожно-немаскированной области с M>0, до выбора колец. Цветные хвосты показывают пороги3,3.5,4sigma; проценты на исходном рисунке обозначают долю затронутых пикселей, а не доверительную вероятность/погрешность. Нормальная однопиксельная гистограмма не является необходимым условием SBF: присутствуют неоднородный шум, PSF-корреляции, смесь условий по радиусу и остаточная структура. Винзорирование — отличие от Jensen, проверенное как чувствительность.',[short+' Images, distance anchors and residuals',source('hist1380')]);
}
{
 const s=base('FFT: от остатка к спектру мощности');
 await image(s,'pk_inner',36,104,518,551,'NGC1380 F150W, внутренняя кольцевая область: исходная панель спектрального фита и его остатка');
 await eq(s,'fourier',589,118,639,92,'P(k)=|F[R]|²/Nuse');
 text(s,'R — остаток внутри маски кольца.\nНормировка — на число\nпригодных пикселей.',591,237,626,103,25);
 bullet(s,'FFT раскладывает изображение\nпо пространственным масштабам.',581,348,648,94,27);
 bullet(s,'Малые k: крупные структуры.\nБольшие k: мелкая структура.',581,461,648,94,27);
 text(s,'Чёрные точки — измеренный P(k);\nкрасная линия — спектральный фит.',591,580,629,83,26);
 note(s,'Быстрое преобразование Фурье вычисляет F[R]. Квадрат модуля нормируется на число пригодных пикселей, затем радиально усредняется. Среднее пригодных пикселей каждого кольца предварительно вычтено, чтобы маска не переносила постоянную составляющую в другие частоты. Здесь реальный график NGC1380F090W, внутреннее кольцо; серые точки и линия относятся к ветви без винзорирования, чёрные и красная — к принятой3.5sigma. Нижняя панель показывает (data−model)/error, а не ещё один спектр. Спектральные отсчёты могут быть коррелированы.',[short+' Spectrum and PSF response',source('pk090')]);
}
{
 const s=base('Как PSF определяет форму измеряемого сигнала');
 await image(s,'psf_growth',34,120,471,462,'F150W: исходная панель encircled energy для ансамбля STPSF');
 await eq(s,'fit',544,124,687,91,'P(k)=P0 E(k)+P1');
 text(s,'E(k) — ожидаемая форма спектра:\nPSF и та же маска, что у данных.',552,247,655,92,28);
 text(s,'P₀ — искомая амплитуда\nкомпоненты с этой формой.',552,365,655,86,28);
 text(s,'P₁ — постоянная компонента\nпринятой спектральной модели.',552,481,655,86,28);
 text(s,'Фит с весами по ошибкам спектра;  k = 0,04–0,25 пикс.⁻¹',43,616,1190,46,27);
 note(s,'Левая панель показывает долю потока PSF внутри радиуса; это не E(k). E(k) строится отдельно: 64 реализации единичного белого поля сворачиваются с PSF единичной суммы, обрабатываются той же маской и FFT-нормировкой. Пять PSF-вариантов учитывают положение на детекторе; штатный размер129. P0 из взвешенного линейного наименьших квадратов. В нашей реализации P1 нельзя безоговорочно называть физическим белым шумом: в F150W он отрицателен, а ковариация отсчётов учтена неполностью. В нижней строке краткая запись допустимого k-интервала, не единицы потока.',[short+' Spectrum and PSF response',source('psf150')]);
}
{
 const s=base('От амплитуды спектра к видимой SBF-величине');
 await eq(s,'corrected',75,132,457,80,'P_SBF=P0−Pr');
 text(s,'Pᵣ — мощность невыявленных шаровых\nскоплений и фоновых галактик.',584,145,637,86,28);
 await eq(s,'magnitude',110,280,1060,91,'mbar=−2.5log10(P_SBF)+ZP_AB');
 text(s,'Нуль-пункт переводит амплитуду в AB-величины с учётом единиц кадра\nи телесного угла пикселя. Делить на модель второй раз не нужно.',53,394,1175,85,27);
 await eq(s,'extinction',87,544,446,69,'mbar0=mbar−A_X');
 text(s,'Затем исправляем поглощение\nпереднего плана в фильтре X.',584,541,646,83,28);
 note(s,'При I и M в MJy/sr Q имеет единицы sqrt(MJy/sr), а P0−Pr — MJy/sr. ZP_AB=−2.5log10(10^6Ωpix/3631), где Ωpix в стеррадианах. Полученная флуктуационная амплитуда уже нормирована на средний свет галактики. Pr оценивает только остаточную мощность неразрешённых источников после маскирования. A_X — поглощение переднего плана. Это видимая флуктуационная величина, не интегральная яркость всей галактики.',[short+' Unresolved sources and apparent magnitude']);
}
{
 const s=base('Калибровка: где появляется цвет и расстояние');
 await eq(s,'anchor',207,115,866,71,'Mbar_X=mbar_X,0−mu_TRGB');
 text(s,'TRGB (вершина ветви красных гигантов) задаёт расстояния калибраторов.',47,204,1191,68,28);
 await eq(s,'colour',195,296,890,74,'Mbar_X(C)=a+b(C−Cref)');
 text(s,'Цвет C = (F090W − F150W)₀ служит индикатором звёздного населения.\nПроверяем, нужен ли наклон b; при b = 0 остаётся постоянный нуль-пункт.',47,397,1191,92,28);
 await eq(s,'distance',143,548,994,73,'mu=mbar0−Mbar; D=10^((mu−25)/5) Mpc');
 text(s,'Цвет не используется для измерения P₀: он проверяется на этапе калибровки.',47,650,1191,34,23,C.blue);
 note(s,'Абсолютная SBF-величина зависит от функции светимости, а цвет — наблюдаемый предиктор популяции. В уравнении M(C) a — нуль-пункт при опорном цвете Cref, b — наклон. Величина mu — модуль расстояния; D в Мпк. Никакой цветовой член не добавляется автоматически. Основной эксперимент сравнивает константу и прямую на всех14 галактиках по AICc и внутренней перекрёстной проверке.',[short+' Introduction',short+' Calibration and comparison strategy']);
}
{
 const s=base('Три разных уровня погрешности');
 await eq(s,'err_measurement',44,139,127,73,'sigma_mbar');
 text(s,'Измерение изображения',215,140,990,44,31,C.blue);
 text(s,'Спектр мощности, PSF, фон и неразрешённые источники.',215,197,992,53,28);
 await eq(s,'err_absolute',44,288,127,73,'sigma_Mbar');
 text(s,'Абсолютная калибровочная точка',215,284,996,46,31,C.blue);
 text(s,'К измерению добавляется индивидуальный TRGB-якорь;\nучитываются общие поправки и их ковариации.',215,341,996,83,28);
 await eq(s,'errmu',44,462,127,73,'sigma_mu');
 text(s,'Предсказанное SBF-расстояние',215,459,997,46,31,C.blue);
 text(s,'Измерение + калибровка + дополнительный разброс.\nДля абсолютной шкалы — также общая ошибка TRGB.',215,516,997,84,28);
 text(s,'Ошибка отдельного измерения SBF не равна полной ошибке расстояния.',41,650,1197,39,27,C.blue);
 note(s,'Триσ отвечают на разные вопросы. Нельзя сравниватьσmbar сσmu как одну метрику. Измерительные вклады распространяются через веса колец; общие фон,PSF,Pr не считаются независимыми для двух колец. Полуразность колец не используется как искусственный нижний предел ошибки. Для Mbar важно учитывать корреляцию поглощения с PaperIV-якорем; при общемA090 оно сокращается в M090. Дополнительныйscatter не доказан как чисто популяционный. Общий нуль-пункт TRGB0.047mag коррелирован между объектами и не добавляется к индивидуальным весам калибровки. Ошибка целевого TRGB входит только в сравнение с TRGB, не в новоеSBFрасстояние.',[short+' Uncertainties']);
}

// 11–20: current article results, using original figures only.
{
 const s=base('Наша выборка: 14 галактик в F150W');
 text(s,'JWST/NIRCam GO-3055   •   E/S0   •   индивидуальные TRGB-якоря Paper IV',38,106,1204,44,27);
 await image(s,'ngc1399_150',41,173,390,371,'NGC1399 F150W original residual panel');
 await image(s,'ngc1404_150',444,173,390,371,'NGC1404 F150W original residual panel');
 await image(s,'ngc4374_150',847,173,390,371,'NGC4374 F150W original residual panel');
 text(s,'F090W используется только для цвета (F090W − F150W)₀.',41,563,1190,37,27);
 block(s,'Основной эксперимент','Все 14 объектов сохранены. Ручного исключения NGC 1399 и других галактик нет.',30,599,1220,87,24);
 note(s,'3Fornax,9широкогоVirgoregion,2Other. Virgo region — классификация области, не строгое членство скопления: включает NGC4636 и переднююNGC4697. Показаны3наглядныхфрагментаF150монтажа для иллюстрации, не отдельная очищенная выборка. Основнойанализ:индивидуальныеPaperIVthin-slice;thick-sliceиclustermeans—проверкичувствительности. Прежние12cleanкалибратораизкурсовойнеиспользуются.',[short+' Images, distance anchors and residuals',source('residual150')]);
}
{
 const s=base('F150W: цветовой член не улучшает калибровку');
 await image(s,'linear150',126,94,1028,508,'Original F150W linear calibration colour-test figure');
 text(s,'Принятая калибровка:',45,608,320,34,24);
 await eq(s,'cal150',360,604,858,43,'Принято M150=−3.208 ±0.024 stat ±0.051 common mag');
 text(s,'LOO RMS: 0,0925 mag без цвета → 0,0981 mag с цветом.',46,657,1190,38,27,C.blue);
 note(s,'Использован исходный linearF150figure с ошибками по обеим осям, всеми14объектами, группамиFornax/Virgo/Other и NGCподписями. Серыйкоридор±σint=.080mag, не доверительныйинтервалкоэффициентов. Bootstrapнаклонвключаетноль; AICcконстанты−23.75,прямой−20.61. ПринятаM150=−3.208±.024stat±.051common;σint=.081. Выводограниченэтойвыборкой:универсальнуюнезависимостьF150отпопуляциинедоказываем.',[short+' F150W: colour-independent calibration',source('linear150')]);
}
{
 const s=base('F150W: принята постоянная калибровка');
 await image(s,'cal150',126,94,1028,516,'Original F150W constant calibration with intrinsic scatter');
 text(s,'Дополнительный разброс σᵢₙₜ = 0,081 mag; все 14 галактик остаются в фите.',40,638,1200,40,27,C.blue);
 note(s,'ПринятаяпрямаяM090=−1.9617+1.8890(C−.5703),σint=.0489mag. Bootstrapσa=.0157,σb=.4424. Серыйкоридор±σint, анеполнаяошибкарасстояния. Все14галактиквходятвфит. ΔAICc(linear−constant)=−9.15. NGC4649остаётсявосновнойвыборке,этоодинизнаиболееотклоняющихсяобъектов(2.49sigma). Преимуществоотноситсяктекущемунабору и внутреннейпроверке.',[short+' F090W: a colour term improves the prediction',source('cal090')]);
}
{
 const s=base('Сравнение с HST F160W: пять общих галактик');
 await image(s,'f160',32,120,1216,444,'Original F150W comparison with Jensen2015 F160W: fluctuation colour, absolute magnitudes, distance moduli');
 text(s,'Среднее смещение μ₁₅₀ − μ₁₆₀ = −0,119 ± 0,133 mag.',42,578,1196,41,29,C.blue);
 text(s,'Значимое смещение шкал не установлено. Оценка ошибок F160W приближённая.',42,639,1196,42,25);
 note(s,'Два неизменённых правыхподграфикаsame8:среднийF150WинижнийF110W. Общийцветоптический(g475−z850)0;дляверхнегоподграфикаобщаяосьповторенатекстом. КрасныеквадратыFornax,синиекружкиVirgoregion. Сераяполоса±sresнаблюдаемогоостаточногоразбросаOLS,включающегоизмерительныесоставляющие;этоНЕσintинеCI. PearsonF150r=.21(p=.611),F110r=.92(p=.0010). Этоважнаяпроверкаспискагалактик/цвета,нонесводитвсёкединственнойфизическойпричине:такжеотличаютсяполосы,обработка,якоря.',[long+' Same-galaxy colour comparison',source('same8')]);
}
{
 const s=base('Проверка расстояний с исключением по одному объекту');
 await image(s,'loo150',125,97,1030,469,'Original F150W LOO distance moduli against TRGB');
 block(s,'Что означает LOO','Фит по 13 галактикам → прогноз для 14-й → повторить для каждой.\nЭто внутренняя проверка, не независимая внешняя выборка.',30,569,1220,118,25);
 note(s,'LOO=leave-one-out. В каждомпрогнозецелеваягалактикаисключенаизкалибровки. Оси—модулирасстоянияmag,штриховаядиагональ—равенство,а нефит. СлеваF150constant,справаF090linear. Сохраненывсеошибкииподписигалактикизстатьи. ОбщаяшкалаTRGBнепроверяетсяпосредствомэтойвнутреннейпроцедуры.',[short+' Distances and interpretation',source('loo150'),source('loo090')]);
}
{
 const s=base('Измерительная погрешность: из чего она складывается');
 await image(s,'measurement150',214,98,852,550,'Original F150W measurement-error variance budget');
 text(s,'Столбцы показывают дисперсию (mag²). Чтобы получить σ, нужен квадратный корень.',35,656,1208,35,24,C.blue);
 note(s,'Горизонтальныесегменты—дисперсииmag²,нелинейноскладываемыеσ. Синий:спектрмощности;серый:фон;оранжевый:PSF;зелёный:остаточныенеразрешённыеисточники;фиолетовый:поглощение. Чтобполучитьσизобщейдлиныстолбца,нужноквадратныйкорень. НаибольшийбюджетуNGC4486связанcфоном/структурой. Этотграфикещёневключаетscatterкалибровкииизнего нельзячитатьошибкурасстояния. F090применяеттотжепринцип,егофигураестьвстатье.',[short+' Uncertainties',source('measurement150')]);
}
{
 const s=base('Полная погрешность расстояния больше измерительной');
 await image(s,'distance150',213,95,854,553,'Original F150W full distance-error variance budget');
 text(s,'Медиана σµ: 0,0865 mag внутри шкалы; 0,0984 mag с общей ошибкой TRGB.',39,654,1201,37,26,C.blue);
 note(s,'ГрафикF090Wсодержитдополнительноцвет,дополнительныйscatter,конечнуюкалибровкуиобщуюTRGBшкалу. Жёлтыйscatter—остаточныйразбросмодели,неможетбытьоднозначноприписанпопуляции. Зелёнобирюзоваяполоса:конечнаяточностькалибровки;коричневая:общаянуль-пунктоваяTRGBошибка. Длина—mag². Медианавнутреннейσmu=.0865/.0587,полнойабсолютной=.0984/.0752дляF150/F090. ОбщийTRGB.047magкоррелированмеждугалактиками. Этооценкапредсказательнойошибки,неLOORMS.',[short+' Predicted distances',source('distance090')]);
}
{
 const s=base('Итоговые расстояния, Мпк');
 const tex=await fs.readFile(path.join(ROOT,'materials/baseline/F150W/analysis/tables/go3055_final_distance_comparison.tex'),'utf8');
 const data=tex.split('\n').filter(l=>l.startsWith('NGC~')).map(l=>l.split('&').map(v=>v.trim()));
 const clean=v=>v.replaceAll('\\ldots','—').replaceAll('$','').replaceAll('\\pm',' ± ').replaceAll('\\','').replaceAll('~',' ').trim().replaceAll('.',',');
 const vals=[['Галактика','TRGB IV','SBF F150W','HST F160W¹'],...data.map(r=>[clean(r[0]),clean(r[1]),clean(r[4]),clean(r[3])])];
 const t=s.tables.add({rows:15,columns:4,left:66,top:119,width:1148,height:479,columnWidths:[245,301,301,301],values:vals});
 t.borders.assign({fill:C.white,width:.5});t.cells.block({row:0,column:0,rowCount:15,columnCount:4}).assign({borders:{fill:C.white,width:.5},margins:{top:0,bottom:0,left:9,right:9},anchor:'center'});
 for(let r=0;r<15;r++){t.rows[r].height=r===0?40:31;for(let c=0;c<4;c++){const cell=t.getCell(r,c);cell.fill=C.white;cell.text.style={typeface:FONT,fontSize:r===0?27:25,color:C.black,alignment:c===0?'left':'center',verticalAlignment:'middle',insets:{top:0,bottom:0,left:9,right:9}};}}
 rule(s,64,117,1152);rule(s,64,160,1152);rule(s,64,593,1152);
 text(s,'F150W: прогнозы LOO; TRGB и F150W включают общую ошибку шкалы.',66,615,1148,34,24);
 text(s,'¹ Jensen et al. (2015). Ошибки восстановлены по приближённому рецепту статьи.',66,658,1148,29,23);
 note(s,'Числаскопированыизактуальнойитоговойтаблицыстатьи,непересчитаныизокруглённыхмодулей. Из5столбцовоставленыTRGB,F150,F090радиразборчивости;Jensenсравнениянеподменяютсяэтойтаблицей. Полныеσсодержатобщуюсистематическуюшкалу,поэтомунезависимоесложениеошибокдвухстолбцовдляоценкисогласиянекорректно.',[short+' Final distances','materials/baseline/F150W/analysis/tables/go3055_final_distance_comparison.tex']);
}
{
 const s=base('Контроль PSF и пределы текущей проверки');
 await image(s,'psf150',40,127,1200,439,'Original F150W PSF encircled energy, stamp size and detector position checks');
 text(s,'Размер PSF 129 → 257 пикс.: сдвиг SBF-величины до 0,0167 mag.',40,583,1200,40,27);
 text(s,'Это чувствительность к выбору PSF, а не доказательство отсутствия систематики.',40,639,1200,47,26,C.blue);
 note(s,'ИсходныйтрёхпанельныйрисунокF150Wизприложения. Слеваencircledenergy,центр129vs257длятрёхрепрезентативныхобъектов,справаразброспозиционныхвариантов. ЧислаF090изпрямогоаналогаэтогорисунка. КонечныйразмерPSF—sensitivitybound,ненезависимаяGaussianσнакаждыйобъект. ОбщийPSFнуль-пунктможетсокращатьсяприSBFкалибровке/прогнозесодинаковымпайплайном. Коррелированныйшум,эмпирическаяPSFипопуляционныеэффектыограничиваютвнешнюютoчность. Медианныеχ²ν19.94/4.48непозволяютобъявлятьспектральнуюмодельисчерпывающей.',[short+' Limitations',source('psf150'),source('psf090')]);
}
{
 const s=base('Основные результаты');
 bullet(s,'Калибровка JWST/NIRCam F150W\nпо 14 индивидуальным расстояниям TRGB.',44,126,1179,91,31);
 bullet(s,'F150W: данные не требуют цветового члена.\nПринята постоянная абсолютная SBF-величина.',44,256,1179,94,31);
 bullet(s,'Пять сравнений с HST F160W не выявляют\nзначимого смещения шкалы расстояний.',44,390,1179,94,31);
 block(s,'Точность в пределах выполненного эксперимента','LOO RMS = 0,0925 mag.\nДля внешней точности нужна независимая проверка.',30,548,1220,125,28);
 note(s,'Заключениенесильнеетекущейстатьи. F150colour-independentмодельконкурентоспособнаиLOOлучшеlinear;это не универсальноенулевоефизическоевлияниепопуляции. F090лучшийвнутреннийрезультатнеравендоказательствуменьшейвнешнейсистематики. Все14объектовсохранены. Длявопросовимеютсяподробныезаметкикметодическимслайдам.',[short+' Conclusions']);
}
await fs.writeFile(path.join(BUILD,'sources.json'),JSON.stringify(manifest,null,2));
await fs.writeFile(path.join(BUILD,'speaker_notes.json'),JSON.stringify(slideNotes,null,2));
const cleanNotes=JSON.parse(await fs.readFile(path.join(BUILD,'notes_clean.json'),'utf8'));
if(cleanNotes.length!==20)throw new Error('Expected exactly 20 speaker notes');
for(let i=0;i<20;i++)P.slides.items[i].speakerNotes.textFrame.setText(cleanNotes[i]);
const candidate=path.join(BUILD,'candidate.pptx');
await (await PresentationFile.exportPptx(P)).save(candidate);
console.log('Draft exported:',candidate);
await finalizePresentation({workspaceDir:WORK,candidatePath:candidate,finalPath:path.join(WORK,'output','SBF_F150W_RU_final.pptx'),pythonExecutable:path.join(RUNTIME,'python/bin/python'),integrityValidatorPath:path.join(SKILL,'container_tools/inspect_presentation_package_integrity.py'),layoutValidatorPath:path.join(SKILL,'container_tools/inspect_presentation_layout_geometry.py'),layoutArgs:['--expected-slide-size-emu','12192000,6858000','--validate-bullet-geometry','--validate-heading-fit','--require-native-table-slide','18'],explicitTotalSlideCount:20,requiredNativeTableOwnerSlides:[18],requiredNativeChartOwnerSlides:[],fontPolicy:{basis:'design',families:[FONT]},verifyArtifactToolImport:true,receiptPath:path.join(BUILD,'f150w_final.validation.json')});
console.log('Finalized revised presentation.');
