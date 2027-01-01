"use strict";
const slider=document.getElementById("pick"), canvas=document.getElementById("matrix"), ctx=canvas.getContext("2d"), layers=JSON.parse(document.getElementById("retention").textContent);
const cn=document.documentElement.lang==="zh-CN",pct=document.getElementById("score"),num=document.getElementById("layer");
function render(layer){
 let row=Math.min(39,Math.max(0,Number(layer)));
 slider.value=row;
 num.textContent=String(row).padStart(2,"0");
 pct.textContent=layers[row][1].toFixed(2)+"%";
 slider.setAttribute("aria-valuetext",(cn?"第 ":"Layer ")+row+(cn?" 层，覆盖率 ":" · coverage ")+pct.textContent);
 ctx.clearRect(0,0,canvas.width,canvas.height);
 for(let i=0;i<40;i++){
  if(i===row){ctx.fillStyle="#447164";ctx.fillRect(0,i*24,canvas.width,23)}
  for(let k=0;k<256;k++){
   const kept=layers[i][0].includes(k);
   ctx.fillStyle=kept?(row===i?"#ffffff":"#b2f77e"):(row===i?"#689684":"#31554f");
   ctx.fillRect(k*10+1,i*24+3,8,17);
  }
 }
}
slider.addEventListener("input",()=>render(slider.value));
canvas.addEventListener("click",e=>{const r=canvas.getBoundingClientRect();render(Math.floor((e.clientY-r.top)/r.height*40))});
render(slider.value);
const entries=Array.from(document.querySelectorAll(".example-nav button")),panels=Array.from(document.querySelectorAll(".example"));
function example(i){entries.forEach((b,j)=>b.setAttribute("aria-pressed",String(i===j)));panels.forEach((p,j)=>p.hidden=i!==j)}
entries.forEach((b,i)=>b.addEventListener("click",()=>example(i)));
example(0);
