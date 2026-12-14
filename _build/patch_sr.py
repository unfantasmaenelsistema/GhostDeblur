import re,pathlib
p=pathlib.Path('index.template.html'); s=p.read_text(encoding='utf8')

# --- CSS
s=s.replace("#cmp.show{display:block}","#cmp.show{display:block}\n#cIn.pix{image-rendering:pixelated}\nselect{background:var(--card2);color:var(--tx);border:1px solid var(--bd);border-radius:10px;padding:8px 12px;font:inherit}")
# --- HTML selector
s=s.replace('  <div id="drop" tabindex="0"','  <div class="row"><select id="mode"></select><select id="scale" class="hidden"></select></div>\n\n  <div id="drop" tabindex="0"',1)
# --- i18n
s=s.replace('foot:"Un proyecto de Un Fantasma en el Sistema · Modelo NAFNet © megvii-model (MIT)"},',
 'm_deblur:"Desenfoque de movimiento (NAFNet)",m_sr:"Pixelado / baja resolución (Real-ESRGAN)",goSr:"Quitar pixelado",scaleLbl:"Ampliar ×",\n'
 'loadingSr:"Cargando el modelo (5 MB)…",how2:"El modo de pixelado usa Real-ESRGAN realesr-general-x4v3 (BSD-3), una red de superresolución compacta: amplía ×4 (o ×2) y reconstruye bordes y texturas.",\n'
 'lim2:"Un mosaico de censura (cara o matrícula pixelada a propósito) no se puede recuperar: la información se destruyó y el modelo solo inventaría detalle plausible.",resizedSr:"Imagen reducida a {n} px de lado largo (la salida será ×4).",\n'
 'foot:"Un proyecto de Un Fantasma en el Sistema · NAFNet © megvii-model (MIT) · Real-ESRGAN © xinntao (BSD-3)"},')
s=s.replace('foot:"A project by Un Fantasma en el Sistema · NAFNet model © megvii-model (MIT)"}};',
 'm_deblur:"Motion blur (NAFNet)",m_sr:"Pixelation / low resolution (Real-ESRGAN)",goSr:"Remove pixelation",scaleLbl:"Upscale ×",\n'
 'loadingSr:"Loading the model (5 MB)…",how2:"Pixelation mode uses Real-ESRGAN realesr-general-x4v3 (BSD-3), a compact super-resolution network: it upscales ×4 (or ×2) and rebuilds edges and textures.",\n'
 'lim2:"A censorship mosaic (a deliberately pixelated face or plate) cannot be recovered: the information is gone and the model would only invent plausible detail.",resizedSr:"Image reduced to {n} px on its long side (output will be ×4).",\n'
 'foot:"A project by Un Fantasma en el Sistema · NAFNet © megvii-model (MIT) · Real-ESRGAN © xinntao (BSD-3)"}};')
s=s.replace('$("t_foot").textContent=T("foot");\n}','$("t_foot").textContent=T("foot");\n  $("t_how").textContent=T("how")+" "+T("how2");\n  const li=document.createElement("li");li.textContent=T("lim2");$("t_lim").appendChild(li);\n  const mv=$("mode").value||"deblur";$("mode").innerHTML="";\n  [["deblur",T("m_deblur")],["sr",T("m_sr")]].forEach(([v,t])=>{const o=document.createElement("option");o.value=v;o.textContent=t;$("mode").appendChild(o)});$("mode").value=mv;\n  const sv=$("scale").value||"4";$("scale").innerHTML="";\n  [4,2].forEach(n=>{const o=document.createElement("option");o.value=n;o.textContent=T("scaleLbl")+n;$("scale").appendChild(o)});$("scale").value=sv;\n  $("go").textContent=$("mode").value==="sr"?T("goSr"):T("go");\n}')

# --- núcleo
a=s.index("/* ---------- estado ---------- */"); b=s.index("const clamp8=v=>")
core=r'''/* ---------- estado ---------- */
const MODES={
  deblur:{model:"models/nafnet_gopro_w32.onnx",tile:256,over:32,scale:1,maxSide:4096,loading:"loadingModel"},
  sr:{model:"models/realesr_general_x4v3.onnx",tile:128,over:16,scale:4,maxSide:1024,loading:"loadingSr"}
};
let srcBmp=null,srcImg=null,srcData=null,W=0,H=0,outCanvas=null,backend="",resizeMsg="";
const sessions={};
const curMode=()=>MODES[$("mode").value];

function setStatus(s,err){$("status").textContent=s;$("status").className="stat"+(err?" err":"")}

/* ---------- carga de imagen ---------- */
function prepare(){
  if(!srcBmp)return;
  const M=curMode();
  let w=srcBmp.width,h=srcBmp.height;resizeMsg="";
  const m=Math.max(w,h);
  if(m>M.maxSide){const k=M.maxSide/m;w=Math.round(w*k);h=Math.round(h*k);
    resizeMsg=T($("mode").value==="sr"?"resizedSr":"resized").replace("{n}",M.maxSide)}
  const c=document.createElement("canvas");c.width=w;c.height=h;
  c.getContext("2d").drawImage(srcBmp,0,0,w,h);
  srcImg=c;W=w;H=h;srcData=c.getContext("2d").getImageData(0,0,w,h);
  outCanvas=null;$("dl").disabled=true;$("go").disabled=false;
  $("info").textContent=w+" × "+h;
  drawCompare(c,c);setStatus(resizeMsg||T("ready"));
}
async function loadFile(f){
  if(!f||!f.type.startsWith("image/")){setStatus(T("notimg"),true);return}
  srcBmp=await createImageBitmap(f);prepare();
}
function onMode(){
  const sr=$("mode").value==="sr";
  $("scale").classList.toggle("hidden",!sr);
  $("go").textContent=sr?T("goSr"):T("go");
  $("cIn").classList.toggle("pix",sr);
  prepare();
}
$("mode").onchange=onMode;
$("drop").onclick=()=>$("file").click();
$("drop").onkeydown=e=>{if(e.key==="Enter"||e.key===" ")$("file").click()};
$("file").onchange=e=>loadFile(e.target.files[0]);
["dragenter","dragover"].forEach(ev=>$("drop").addEventListener(ev,e=>{e.preventDefault();$("drop").classList.add("over")}));
["dragleave","drop"].forEach(ev=>$("drop").addEventListener(ev,e=>{e.preventDefault();$("drop").classList.remove("over")}));
$("drop").addEventListener("drop",e=>loadFile(e.dataTransfer.files[0]));
window.addEventListener("paste",e=>{const f=[...e.clipboardData.files][0];if(f)loadFile(f)});

/* ---------- modelo ---------- */
function getSession(key){
  if(sessions[key])return sessions[key];
  const M=MODES[key];
  const p=(async()=>{
    ort.env.wasm.wasmPaths=new URL("ort/",document.baseURI).href;
    ort.env.wasm.numThreads=1; // GitHub Pages no manda COOP/COEP: sin hilos
    setStatus(T(M.loading));
    const buf=await (await fetch(M.model)).arrayBuffer();
    const eps=[];
    if(navigator.gpu){
      try{const ad=await navigator.gpu.requestAdapter(); if(ad)eps.push("webgpu")}catch(e){}
    }
    eps.push("wasm");
    let lastErr;
    for(const ep of eps){
      try{
        const s=await ort.InferenceSession.create(buf,{executionProviders:[ep],graphOptimizationLevel:"all"});
        backend=ep.toUpperCase();return s;
      }catch(e){lastErr=e;console.warn("EP falló",ep,e)}
    }
    throw lastErr;
  })();
  sessions[key]=p;
  p.catch(()=>{delete sessions[key]});
  return p;
}

/* ---------- inferencia por teselas ---------- */
const mir=(i,n)=>{if(n===1)return 0;const p=2*n-2;i=((i%p)+p)%p;return i<n?i:p-i};
function weightWin(n,over){ // rampa lineal en los bordes solapados
  const w=new Float32Array(n);
  for(let i=0;i<n;i++){const d=Math.min(i,n-1-i);w[i]=Math.min(1,(d+1)/over)}
  return w;
}
async function run(){
  if(!srcData)return;
  $("go").disabled=true;$("dl").disabled=true;$("mode").disabled=true;
  const t0=performance.now();
  const key=$("mode").value, M=MODES[key], TILE=M.tile, S=M.scale, STRIDE=TILE-M.over;
  try{
    const sess=await getSession(key);
    const px=srcData.data, OW=W*S, OH=H*S, oplane=OW*OH, TO=TILE*S;
    const acc=new Float32Array(oplane*3), wsum=new Float32Array(oplane);
    const win=weightWin(TO,M.over*S);
    const xs=[],ys=[];
    for(let x=0;;x+=STRIDE){xs.push(x);if(x+TILE>=W)break}
    for(let y=0;;y+=STRIDE){ys.push(y);if(y+TILE>=H)break}
    const total=xs.length*ys.length;let n=0;
    $("prog").classList.remove("hidden");$("prog").max=total;$("prog").value=0;
    const inBuf=new Float32Array(3*TILE*TILE);
    for(const y0 of ys)for(const x0 of xs){
      for(let ty=0;ty<TILE;ty++){
        const sy=mir(y0+ty,H);
        for(let tx=0;tx<TILE;tx++){
          const sx=mir(x0+tx,W), p=(sy*W+sx)*4, o=ty*TILE+tx;
          inBuf[o]=px[p]/255;inBuf[TILE*TILE+o]=px[p+1]/255;inBuf[2*TILE*TILE+o]=px[p+2]/255;
        }
      }
      const res=await sess.run({input:new ort.Tensor("float32",inBuf,[1,3,TILE,TILE])});
      const out=res.output.data, TT=TO*TO;
      const X0=x0*S, Y0=y0*S;
      for(let ty=0;ty<TO;ty++){
        const y=Y0+ty;if(y>=OH)break;
        for(let tx=0;tx<TO;tx++){
          const x=X0+tx;if(x>=OW)break;
          const wgt=win[ty]*win[tx], o=ty*TO+tx, i=y*OW+x;
          acc[i]+=out[o]*wgt;acc[oplane+i]+=out[TT+o]*wgt;acc[2*oplane+i]+=out[2*TT+o]*wgt;
          wsum[i]+=wgt;
        }
      }
      n++;$("prog").value=n;
      setStatus(T("running")+" "+n+"/"+total+"…");
      await new Promise(r=>setTimeout(r,0)); // deja respirar a la UI
    }
    let oc=document.createElement("canvas");oc.width=OW;oc.height=OH;
    const octx=oc.getContext("2d"), id=octx.createImageData(OW,OH), d=id.data;
    for(let i=0;i<oplane;i++){
      const k=1/wsum[i], p=i*4;
      d[p]=clamp8(acc[i]*k);d[p+1]=clamp8(acc[oplane+i]*k);d[p+2]=clamp8(acc[2*oplane+i]*k);d[p+3]=255;
    }
    octx.putImageData(id,0,0);
    if(key==="sr"&&$("scale").value==="2"){ // ×4 de la red → ×2 reduciendo con suavizado
      const c2=document.createElement("canvas");c2.width=W*2;c2.height=H*2;
      const g=c2.getContext("2d");g.imageSmoothingEnabled=true;g.imageSmoothingQuality="high";
      g.drawImage(oc,0,0,W*2,H*2);oc=c2;
    }
    outCanvas=oc;drawCompare(srcImg,oc);
    $("info").textContent=W+" × "+H+" → "+oc.width+" × "+oc.height;
    $("dl").disabled=false;
    setStatus(T("done")+" "+((performance.now()-t0)/1000).toFixed(1)+" s · "+T("backend")+": "+backend);
  }catch(e){
    console.error(e);setStatus("Error: "+(e&&e.message||e),true);
  }finally{
    $("prog").classList.add("hidden");$("go").disabled=false;$("mode").disabled=false;
  }
}
'''
s=s[:a]+core+s[b:]
# applyLang debe poder llamarse antes de que exista onMode; llamar a onMode tras applyLang inicial
s=s.replace('applyTheme(localStorage.getItem("gd_theme")||"dark");applyLang();','applyTheme(localStorage.getItem("gd_theme")||"dark");applyLang();')
s=s.replace('</script>\n</body>','onMode();\n</script>\n</body>')
# comparador: el lienzo superior debe medir como el inferior aunque difiera el tamaño en píxeles
p.write_text(s,encoding='utf8')
