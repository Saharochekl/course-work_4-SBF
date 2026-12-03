import fs from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { execFileSync } from 'node:child_process';

const build=path.dirname(fileURLToPath(import.meta.url));
const paper=path.resolve(build,'../../..');
const assets=path.join(build,'assets');
await fs.mkdir(assets,{recursive:true});
const figures={
 residual150:'go3055_final_working_residuals',
 residual090:'go3055_f090w_final_working_residuals',
 cal150:'go3055_f150w_article_calibration',
 linear150:'go3055_f150w_article_calibration_linear',
 cal090:'go3055_f090w_article_calibration',
 same8:'go3055_article_same8_three_band_color_comparison',
 loo150:'go3055_f150w_article_loo_recovery',
 loo090:'go3055_f090w_article_loo_recovery',
 measurement150:'go3055_f150w_article_measurement_error_budget',
 measurement090:'go3055_f090w_article_measurement_error_budget',
 distance150:'go3055_f150w_article_distance_error_budget',
 distance090:'go3055_f090w_article_distance_error_budget',
 psf150:'go3055_f150w_psf_normalization_sensitivity',
 psf090:'go3055_f090w_psf_normalization_sensitivity',
 hist1380:'ngc_1380_f150w_f090w_normalized_full_pixel_histograms',
 pk150:'ngc_1380_f150w_pk_fit_comparison',
 pk090:'ngc_1380_f090w_pk_fit_comparison',
 f160:'go3055_f150w_article_f160w_comparison',
 winsor:'go3055_f150w_f090w_article_winsorization',
};
const manifest=[];
for(const [name,stem] of Object.entries(figures)){
 const source=path.join(paper,'materials/pasa/figures',stem+'.pdf');
 execFileSync('/opt/homebrew/bin/pdftoppm',['-png','-singlefile','-scale-to',name.startsWith('residual')?'4200':'2600',source,path.join(assets,name)]);
 manifest.push({asset:name+'.png',source:path.relative(paper,source),operation:'PDF rasterization; no scientific changes'});
}
await fs.writeFile(path.join(assets,'sources.json'),JSON.stringify(manifest,null,2));

// Proper LaTeX typesetting replaces the former Unicode approximations.
const equations={
 definition:String.raw`\overline f=\frac{\operatorname{Var}(F)}{\langle F\rangle}`,
 toy:String.raw`\langle F\rangle=Nf,\qquad \operatorname{Var}(F)=Nf^2`,
 normalise:String.raw`Q=\frac{I-M}{\sqrt M}`,
 fourier:String.raw`P(\boldsymbol{k})=\frac{\left|\mathcal F[R]\right|^2}{N_{\rm use}}`,
 fit:String.raw`P(k)=P_0E(k)+P_1`,
 corrected:String.raw`P_{\rm SBF}=P_0-P_r`,
 magnitude:String.raw`\overline m=-2.5\log_{10}P_{\rm SBF}+ZP_{\rm AB}`,
 extinction:String.raw`\overline m_0=\overline m-A_X`,
 distance:String.raw`\mu=\overline m_0-\overline M,\qquad D=10^{(\mu-25)/5}\;{\rm Mpc}`,
 anchor:String.raw`\overline M_X=\overline m_{X,0}-\mu_{\rm TRGB}`,
 population:String.raw`\overline L=\frac{\sum_i n_iL_i^2}{\sum_i n_iL_i}`, 
 colour:String.raw`\overline M_X(C)=a+b(C-C_{\rm ref})`,
 cal150:String.raw`\overline M_{150}=-3.208\pm0.024_{\rm stat}\pm0.051_{\rm common}`,
 cal090:String.raw`\overline M_{090}=-1.962+1.889(C-0.570)`,
 err_measurement:String.raw`\sigma_{\overline m}`,
 err_absolute:String.raw`\sigma_{\overline M}`,
 errmu:String.raw`\sigma_\mu`,
 fluxdistance:String.raw`\overline f\propto D^{-2}`,
};
const math=path.join(assets,'math');await fs.mkdir(math,{recursive:true});
for(const [name,equation] of Object.entries(equations)){
 const tex=String.raw`\documentclass[border=3pt]{standalone}
\usepackage{amsmath,amssymb,xcolor}
\begin{document}
\color[HTML]{F2F2F5}
$\displaystyle `+equation+String.raw`$
\end{document}`;
 await fs.writeFile(path.join(math,name+'.tex'),tex);
 execFileSync('/Library/TeX/texbin/pdflatex',['-interaction=batchmode','-halt-on-error','-output-directory',math,path.join(math,name+'.tex')],{stdio:'pipe'});
 execFileSync('/opt/homebrew/bin/pdftocairo',['-png','-transp','-singlefile','-r','500',path.join(math,name+'.pdf'),path.join(math,name)]);
}
console.log('Article figure assets and LaTeX equations prepared.');
