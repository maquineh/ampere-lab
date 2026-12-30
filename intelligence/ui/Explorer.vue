<script setup>
import {ref,computed} from 'vue'
const tenant=ref(''), token=ref(''), projects=ref(''), filter=ref(''), status=ref('Informe o tenant e os projetos para consultar o grafo.'), active=ref(null), data=ref(null), busy=ref(false)
const points=computed(()=>Object.fromEntries((data.value?.nodes||[]).map((n,i,a)=>{
 const angle=i*2*Math.PI/a.length, radius=a.length===1?0:230-(i%3)*48
 return [n.id,{...n,x:340+radius*Math.cos(angle),y:270+radius*Math.sin(angle)}]
})))
const linked=e=>[e.source,e.target].includes(active.value)
async function load(){
 busy.value=true;data.value=null;active.value=null;status.value='Verificando permissões…'
 try{
 const r=await fetch('/graph',{method:'POST',headers:{Authorization:'Bearer '+token.value,'X-Ampere-Tenant':tenant.value,'Content-Type':'application/json'},body:JSON.stringify({projects:projects.value.split(',').map(Number),filter:filter.value})})
 if(!r.ok)throw Error('HTTP '+r.status)
 const d=await r.json();data.value=d;active.value=d.nodes[0]?.id
 status.value=d.nodes.length+' de '+d.total+' símbolos · '+d.edges.length+' vínculos visíveis'
 }catch(e){status.value='Consulta indisponível · '+e.message}finally{busy.value=false}
}
</script>
<template>
<header>AMPERE LAB　 /　 0.9 <a href="/">Desempenho ↗</a></header>
<h1>Mapa de dependências</h1>
<form @submit.prevent="load">
<input v-model="tenant" placeholder="Tenant" aria-label="Tenant" required>
<input v-model="projects" placeholder="Projetos · 44,45" aria-label="Projetos" required>
<input v-model="token" type="password" autocomplete="off" placeholder="Token de leitura" aria-label="Token" required>
<input v-model="filter" placeholder="Filtrar símbolo" aria-label="Símbolo">
<button :disabled="busy">Explorar</button>
</form>
<p role="status">{{status}}</p>
<main v-if="data"><section><small>● Símbolo　 <b>━ HTTP</b>　 ━ Referência</small>
<svg viewBox="0 0 680 540">
<line v-for="e in data.edges" :x1="points[e.source].x" :y1="points[e.source].y" :x2="points[e.target].x" :y2="points[e.target].y" :stroke="e.kind==='HTTP'?'#ffbf70':'#80c9ed'" :opacity="linked(e)?1:0.16" :stroke-width="linked(e)?3:1"/>
<g v-for="n in points" :transform="'translate('+n.x+' '+n.y+')'" tabindex="0" role="button" :aria-label="n.name" @click="active=n.id" @keydown.enter="active=n.id"><title>{{n.project}} · {{n.name}}</title>
<circle :r="active===n.id?10:6" :fill="active===n.id?'#ffbf70':'#74eed5'"/>
<text v-if="active===n.id||data.nodes.length<18" text-anchor="middle" y="-15" fill="white">{{n.name.slice(0,19)}}</text></g></svg></section>
<aside v-if="points[active]"><small>PROJETO {{points[active].project}}</small><h2>{{points[active].name}}</h2><p>{{points[active].path}} · linha {{points[active].line}}</p><code>{{points[active].sha}}</code>
<h3>Vínculos possíveis</h3>
<button v-for="e in data.edges.filter(linked)" @click="active=e.source===active?e.target:e.source">{{e.kind}} · {{e.source===active?'→':'←'}} {{points[e.source===active?e.target:e.source].name}}</button></aside></main>
</template>
<style>
*{box-sizing:border-box}body{background:#0b141c;color:#effaff;max-width:1250px;margin:5vh auto;padding:0 4%;font:16px system-ui}header,small,a{color:#74eed5}a{float:right}h1{font-size:clamp(28px,4vw,52px);letter-spacing:-.04em}form,main{display:flex;gap:12px;flex-wrap:wrap}input,button,section,aside{background:#142430;color:white;border:1px solid #324650;border-radius:12px;padding:15px;min-width:0}input{flex:1 1 160px}section{flex:3 1 480px}aside{flex:1 1 240px;overflow-wrap:anywhere}button,g{cursor:pointer}button{background:#74eed5;color:#13202a;font-weight:bold}aside button{display:block;margin:8px 0;background:#203746;color:white;max-width:100%}b{color:#ffbf70}p,code{color:#a0b8c8}svg{width:100%}
</style>
