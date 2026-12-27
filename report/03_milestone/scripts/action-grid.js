// Row = lateral request, column = acceleration. The PD baseline has no action ID.
customElements.define('action-grid', class extends HTMLElement {
  constructor(){
    super();
    const root=this.attachShadow({mode:'open'});
    root.innerHTML=`
    <style>
      :host{display:block;margin:8px 0;font:13px/1.25 system-ui,sans-serif;color:#41566b}
      :host([hidden]){display:none}
      table{width:100%;border-spacing:3px;table-layout:fixed;font-variant-numeric:tabular-nums}
      th,td{padding:4px 1px;border-radius:4px;text-align:center}
      th{font-weight:500;font-size:12px}
      th:first-child{width:32%;text-align:left}
      td{background:#ecf1f6;font-weight:600}
      th.on{color:#184e86;background:#dbe9f6;font-weight:700}
      td.on{outline:2px solid #102f52;outline-offset:-2px;background:#245b94;color:white}
    </style>
    <table aria-label="Selected action by steering request and acceleration">
      <thead><tr><th></th><th>Brake</th><th>Hold speed</th><th>Accelerate</th></tr></thead>
      <tbody>${['Hold reference','Toward target','Toward source'].map((label,row)=>
        '<tr><th scope="row">'+label+'</th>'+[0,1,2].map(col=>'<td>'+(3*row+col)+'</td>').join('')+'</tr>'
      ).join('')}</tbody>
    </table>`;
    this.table=root.querySelector('table');
  }
  set probabilities(values){
    if(this.values===values)return;
    this.values=values;
    paintActionProbabilities(this.table.querySelectorAll('td'),values);
  }
  set action(id){
    if(this.selected===id)return;
    this.selected=id;
    const rows=this.table.rows, row=rows[1+Math.floor(id/3)], col=1+id%3;
    this.table.querySelectorAll('.on').forEach(cell=>cell.classList.remove('on'));
    rows[0].cells[0].textContent='Action '+id;
    for(const cell of [row.cells[0],rows[0].cells[col],row.cells[col]])cell.classList.add('on');
  }
});

// Use the same scale across decisions so a change in confidence stays visible.
function paintActionProbabilities(cells,values){
  cells.forEach((cell,id)=>{
    if(!values){
      cell.textContent=id;
      cell.style.removeProperty('background');
      cell.style.removeProperty('color');
      return;
    }
    const p=values[id], shade=Math.sqrt(p);
    cell.style.background='color-mix(in srgb, #104681 '+(shade*100)+'%, #f5f9fd)';
    cell.style.color=shade>.61?'white':'#081e35';
    const percent=document.createElement('div');
    percent.textContent=(p*100).toFixed(1)+'%';
    cell.replaceChildren(String(id),percent);
  });
}
