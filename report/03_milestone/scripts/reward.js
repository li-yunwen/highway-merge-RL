// Use the recorded clearance deductions from the trained Simple 04 replay.
customElements.define('merge-reward', class extends HTMLElement {
  connectedCallback() {
    const run = clips.find(c => c.key === 'seq_current_0_simple_04');
    const bars = run.costs.slice(1).map((cost,i) =>
      '<rect x="'+(52+i*12)+'" y="'+(112-500*cost)+'" width="10" height="'+500*cost+'"><title>'+
      ((i+1)/10).toFixed(1)+' s · −'+cost.toFixed(3)+' points</title></rect>').join('');
    const peak = run.costs.indexOf(Math.max(...run.costs))/10;
    this.attachShadow({mode:'open'}).innerHTML = `
      <style>
        :host{display:block;margin:1em 0;font-variant-numeric:tabular-nums}
        .outcomes,.steps{display:grid;gap:1em;margin:.5em 0 1.1em}
        .outcomes{grid-template-columns:repeat(3,1fr);text-align:center;border-block:1px solid #bdc8d2;padding:.6em 0}
        .outcomes b{display:block;font-size:1.6em;line-height:1.15}
        .outcomes span,.steps{font-size:.9em}
        .steps{grid-template-columns:1fr 1fr}
        .steps b{color:#164ea0}
        .steps div{margin:.25em 0}
        strong{font-weight:bold} svg{display:block;width:100%;max-width:800px;margin:.4em auto}
        small{display:block;line-height:1.4}
        @media(max-width:620px){.steps{grid-template-columns:1fr;gap:.2em}.outcomes{gap:.3em;font-size:.86em}}
      </style>
      <strong>Once, at the end of the episode</strong>
      <div class="outcomes">
        <span><b>+10</b>Successful merge</span>
        <span><b>−5</b>Timeout</span>
        <span><b>−10</b>Collision or road departure</span>
      </div>
      <strong>Every 0.1 s during the drive</strong>
      <div class="steps">
        <div><b>Progress</b>
          <div>+1 per metre closer to the target lane center</div>
          <div>−1 per metre farther from it</div>
          <div>+0.005 per metre forward</div>
        </div>
        <div><b>Driving costs</b>
          <div>−0.01 for elapsed time</div>
          <div>−0.008 for either nonzero acceleration command</div>
          <div>−0.006 per m/s away from 9 m/s</div>
        </div>
      </div>
      <strong>Clearance penalty · up to 0.20 points per step</strong>
      <div>We project current velocities 2 s ahead. The penalty grows when cars are close laterally <em>and</em> have too little space between bumpers.</div>
      <svg viewBox="0 0 700 150" role="img" aria-label="Clearance cost per step in Simple 04, peaking at 4.4 seconds and falling to zero by the merge.">
        <path d="M52 12H676M52 62H676M52 112H676" fill="none" stroke="#bdc8d2"/>
        <g fill="currentColor" font-size="15" text-anchor="end"><text x="45" y="17">0.20</text><text x="45" y="67">0.10</text><text x="45" y="117">0</text></g>
        <g fill="#245b94">${bars}</g>
        <g fill="currentColor" font-size="15" text-anchor="middle">
          ${[0,1,2,3,4,5].map(t=>'<text x="'+(52+120*t)+'" y="135">'+t+' s</text>').join('')}
        </g>
      </svg>
      <small><b>Simple 04 · Current, seed 0.</b> Each bar shows the points deducted in one step. The penalty first reaches its maximum at ${peak.toFixed(1)} s. Ego completes the merge at ${run.elapsed.toFixed(1)} s with ${run.safety_cost.toFixed(2)} points deducted for clearance.</small>
    `;
  }
});
