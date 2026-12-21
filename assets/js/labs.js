/* Independent analytical examples. No network requests. */
(() => {
  const {sqrt,exp,expm1,log,pow,tanh}=Math;
  const L=(id,en)=>document.documentElement.lang.startsWith('en')?en:id;
  const label=(a,b)=>[a,b];
  const fmt=x=>Math.abs(x)>0 && Math.abs(x)<0.001?x.toExponential(2):Number(x.toFixed(4)).toString();
  function solver(n,bias){
    const s=l=>1/sqrt(1+exp(2*l)), a=l=>exp(l)*s(l), V=l=>.25*a(l)**2+s(l)**2;
    const eps=(x,l)=>(1+bias)*s(l)*x/V(l);
    const h=6/n;
    let x=1;
    for(let i=0;i<n;i++){
      const l=-3+i*h,m=l+h/2;
      const u=a(m)*x/a(l)-s(m)*expm1(h/2)*eps(x,l);
      x=a(l+h)*x/a(l)-s(l+h)*expm1(h)*eps(u,m);
    }
    return Math.abs(x-sqrt(V(3)/V(-3)));
  }
  const configs={
    ddpm:['ᾱ',.01,.99,.01,.5,label('MSE · ε','MSE · x₀'),a=>[a,1-a],L('Data Gaussian standar. Keduanya menggunakan prediksi optimal yang sama.','Standard Gaussian data. Both errors come from the same optimal prediction.')],
    discretediff:['β',0,1,.01,.2,label('P(A) · t = 9','P(A) · t = 10'),b=>[.5+.5*(1-2*b)**9,.5+.5*(1-2*b)**10],L('Mulai dari A. Perhatikan langkah ganjil dan genap di dekat β = 1.','Start from A. Compare odd and even steps near β = 1.')],
    ddim:['η',0,1,.01,.5,label(L('Korelasi','Correlation'),L('Varians awal','Earlier variance')),e=>[sqrt(1-e*e*(1-.25/.81)/.75),.19],'a = 0.25   ·   b = 0.81   ·   x₀ '+L('tetap','fixed')],
    ncsn:['x',-4,4,.02,0,label('p = 0.5','p = 0.9'),x=>[.5,.9].map(p=>(2*tanh(2*x/.3725+.5*log(p/(1-p)))-x)/.3725),L('Score campuran pada σ = 0,5. p adalah bobot kelompok kanan.','Mixture score at σ = 0.5. p is the weight of the right cluster.')],
    sde:[L('Jumlah langkah','Steps'),1,128,1,16,label('SDE','ODE'),n=>[1,.5].map(c=>{let v=4;const h=3/n;for(let j=n;j>0;j--)v=v*(1-c*h/(1+j*h))**2+(c===1?h:0);return v}),L('Varians terminal teoretis setelah diskretisasi. Target = 1.','Theoretical endpoint variance after discretization. Target = 1.')],
    dpm_solver:['NFE',8,128,2,16,label(L('Tanpa bias','Unbiased'),L('Bias 2%','2% bias')),k=>[solver(k/2,0),solver(k/2,.02)],L('Error absolut pada titik akhir. Kedua kurva memakai solver titik tengah.','Absolute endpoint error. Both curves use the midpoint solver.')],
    edm_diff:['log₁₀ σ',-3,1,.02,-.3,label('c skip','c out'),x=>[.25/(.25+10**(2*x)),.5*10**x/sqrt(.25+10**(2*x))],L('σ data = 0,5. Layar memakai logaritma basis 10 untuk sumbu horizontal.','σ data = 0.5. The horizontal axis uses base-10 logarithms.')],
    style_tts:[L('Batas awal vokal (frame)','Vowel onset (frames)'),1,9,.05,4,label(L('Bobot vokal · frame 6','Vowel weight · frame 6'),L('Bobot /m/ · frame 6','/m/ weight · frame 6')),d=>{
      const sum=(start,n)=>Array.from({length:n},(_,i)=>exp(-.5*((6-start-i-1)/1.5)**2)).reduce((a,b)=>a+b,0);
      const m=exp(sum(0,4)),v=exp(sum(d,8)),s=exp(sum(12,5));
      return [v/(m+v+s),m/(m+v+s)]},L('Hanya profil vokal yang digeser. Dua profil lain ditahan tetap.','Only the vowel profile moves. The two other profiles stay fixed.')],
    canope:['ρ',.01,1,.01,.2,label('θ = (1, 0)','θ = (0, 1)'),r=>[1/(3-r)**2,1/(1+r)**2],L('Excess risk untuk dua target dengan penalti ridge μ = 1.','Excess risk for two targets with ridge penalty μ = 1.')]
  };
  document.querySelectorAll('.note-lab').forEach((box,i)=>{
    const [title,lo,hi,step,v,labels,f,caption]=configs[box.dataset.topic];
    const count=Math.round((hi-lo)/step);
    const points=Array.from({length:count+1},(_,j)=>f(lo+j*step));
    const bottom=Math.min(0,...points.flat()),top=Math.max(...points.flat());
    const X=j=>60+450*j/count,Y=y=>148-125*(y-bottom)/(top-bottom);
    const series=[0,1].map(k=>'<polyline fill="none" stroke="var(--'+['first','second'][k]+')" stroke-width="2.7" '+(k?'stroke-dasharray="7 4"':'')+' points="'+points.map((p,j)=>X(j)+','+Y(p[k])).join(' ')+'"/>').join('');
    box.innerHTML='<label for="probe-'+i+'">'+title+'<output></output></label><input id="probe-'+i+'" type="range" min="'+lo+'" max="'+hi+'" step="'+step+'" value="'+v+'"><div class="measures"><span class="s1">● '+labels[0]+'　<b></b></span><span class="s2">◆ '+labels[1]+'　<b></b></span></div><svg viewBox="0 0 540 184" aria-hidden="true"><g stroke="currentColor" opacity=".25"><path d="M60 23H510 M60 148H510 M60 23V148"/><path d="M60 '+Y(0)+'H510"/></g><g font-size="14" fill="currentColor"><text x="52" y="28" text-anchor="end">'+Number(top.toPrecision(3))+'</text><text x="52" y="152" text-anchor="end">'+Number(bottom.toPrecision(3))+'</text><text x="60" y="173">'+lo+'</text><text x="510" y="173" text-anchor="end">'+hi+'</text></g>'+series+'<line y1="18" y2="153" stroke="currentColor" opacity=".5"/><circle r="5" fill="var(--first)"/><circle r="5" fill="var(--second)"/></svg><small>'+caption+'</small>';
    const input=box.querySelector('input');
    const draw=()=>{
      const x=Number(input.value),j=Math.round((x-lo)/step),ys=points[j];
      box.querySelector('output').textContent=fmt(x);
      const rule=box.querySelector('line');
      for(const attr of ['x1','x2'])rule.setAttribute(attr,X(j));
      box.querySelectorAll('circle').forEach((c,k)=>{c.setAttribute('cx',X(j));c.setAttribute('cy',Y(ys[k]));box.querySelectorAll('b')[k].textContent=fmt(ys[k])});
      input.setAttribute('aria-valuetext',fmt(x)+', '+labels.map((s,k)=>s+' '+fmt(ys[k])).join(', '));
    };
    input.addEventListener('input',draw);
    draw();
  });
})();
