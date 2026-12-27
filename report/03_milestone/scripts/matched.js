const matchedAssets = new URL('../assets/', document.currentScript.src);
customElements.define('matched-replays', class extends HTMLElement {
  connectedCallback(){
    const cases = [
      ['21','Current collision',4.6,'Held-out 21. Current makes contact with V1 at 4.6 s. History lets V1 pass and merges at 6.7 s.'],
      ['medium_03','History collision',4.3,'Medium 03 (Figure 4b in the milestone). History makes contact with V2. Current merges at 6.3 s and PD at 12.5 s.'],
      ['16','Both A2C collide',5.9,'Held-out 16. Both A2C policies make contact with V2. PD waits until 13.3 s to steer and merges at 17.9 s.'],
      ['3','PD timeout',19.5,'Held-out 03. PD starts steering just 0.5 s before timeout. Current and History finish at 7.5 s and 8.4 s.'],
      ['22','All succeed',3,'Held-out 22. History starts shifting its reference at 3.0 s and Current at 4.5 s. They finish at 8.3 s and 10.0 s.']
    ];
    const root = this.attachShadow({mode:'open'});
    root.innerHTML = `
      <style>
        :host{display:block;margin:1em 0}
        nav,footer{display:flex;flex-wrap:wrap;gap:.4em;align-items:center}
        button{font:inherit;font-size:.86em;color:#174e89;background:white;border:1px solid #b5c4d3;padding:.3em .6em;cursor:pointer}
        button[aria-pressed=true]{background:#174e89;color:white;border-color:#174e89}
        video{display:block;width:100%;height:auto;margin:.5em 0}
        footer{justify-content:space-between;font-size:.9em}
        p{margin:.45em 0;font-size:.92em}
      </style>
      <nav aria-label="Matched scenarios"></nav>
      <video controls muted playsinline preload="metadata" width="1280" height="720"></video>
      <footer><span>Same start · A2C seed 0 · Blue marks Ego · Green marks the PD gap</span><button></button></footer>
      <p aria-live="polite"></p>`;
    const video=root.querySelector('video'), jump=root.querySelector('footer button');
    function select([key,label,time,caption]){
      video.pause();
      for(const b of root.querySelectorAll('nav button')) b.setAttribute('aria-pressed',b.textContent===label);
      video.poster=new URL('matched_'+key+'.jpg',matchedAssets);
      video.src=new URL('matched_'+key+'.mp4',matchedAssets);
      video.setAttribute('aria-label',caption);
      root.querySelector('p').textContent=caption;
      jump.textContent='Inspect '+time.toFixed(1)+' s';
      jump.onclick=()=>{video.pause();video.currentTime=time};
    }
    for(const item of cases){
      const b=document.createElement('button');
      b.textContent=item[1];b.onclick=()=>select(item);
      root.querySelector('nav').append(b);
    }
    select(cases[0]);
  }
});
