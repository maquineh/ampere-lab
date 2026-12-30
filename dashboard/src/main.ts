import {createApp,ref,watch} from 'vue/dist/vue.esm-bundler.js'
import {Ampere,type Hit} from '../../sdk/ampere'
import './style.css'
createApp({
 setup(){
  const tenant=ref(''),project=ref(''),token=ref(''),query=ref(''),hits=ref<Hit[]>([])
  const stats=ref<{documents:number,dimensions:number}|null>(null)
  const busy=ref(false),notice=ref(''),elapsed=ref('—')
  let generation=0
  watch([tenant,project,token],()=>{generation++;stats.value=null;hits.value=[];notice.value='';elapsed.value='—';query.value=''})
  async function run(mode:string,file?:File){
   const current=generation
   const api=new Ampere('/api',tenant.value,project.value,token.value)
   busy.value=true;notice.value='';hits.value=[]
   try{
    if(mode==='search'){
     const t=performance.now()
     const result=await api.search(query.value,10)
     if(current!==generation)return
     elapsed.value=(performance.now()-t).toFixed(1)+' ms';hits.value=result
     notice.value=result.length+' resultados'
    }else{
     if(file){
      if(file.size>16*1024*1024)throw Error('Limite de 16 MiB')
      const payload=JSON.parse(await file.text())
      if(current!==generation)return
      const n=await api.graphify(payload)
      if(current!==generation)return
      notice.value=n+' nós importados'
     }
     const result=await api.send<{documents:number,dimensions:number}>('stats')
     if(current===generation)stats.value=result
    }
   }catch(e){if(current===generation){notice.value=String(e);stats.value=null}}
   finally{busy.value=false}
  }
  function upload(e:Event){const input=e.target as HTMLInputElement;const f=input.files?.[0];input.value='';if(f)run('import',f)}
  return {tenant,project,token,query,hits,stats,busy,notice,run,elapsed,upload}
 },
 template:`
 <header><div><b class="logo">∿</b><strong>Ampere Lab</strong> <small>v0.6</small></div><span :class="{live:stats}">● {{stats?'Coleção carregada':'Sem conexão'}}</span></header>
 <main>
 <p class="eyebrow">CONSOLE / PROJETOS</p>
 <h1>Explorar coleção</h1>
 <form class="connect" @submit.prevent="run('connect')">
 <label>Tenant<input v-model.trim="tenant" placeholder="equipe" autocomplete="off"></label>
 <label>Projeto GitLab<input v-model.trim="project" inputmode="numeric" placeholder="ID numérico"></label>
 <label>Token Keycloak<input type="password" autocomplete="off" v-model.trim="token" placeholder="Token de acesso"></label>
 <button :disabled="busy">Conectar</button></form>
 <section><article>Documentos<strong>{{stats?.documents ?? '—'}}</strong></article><article>Dimensões<strong>{{stats?.dimensions ?? '—'}}</strong></article><article>Última consulta<strong>{{elapsed}}</strong></article></section>
 <div class="panel"><div class="title"><h2>Busca híbrida</h2><label class="import" v-if="stats && !busy">↑ Importar Graphify<input type="file" accept=".json" @change="upload"></label></div>
 <form @submit.prevent="run('search')"><input aria-label="Consulta" v-model.trim="query" placeholder="Buscar funções, arquivos e conceitos…" required><button :disabled="busy||!stats||!query">Buscar</button></form>
 <p role="status">{{busy?'Processando…':notice || (stats?'Digite uma consulta para começar.':'Conecte uma coleção para pesquisar.')}}</p>
 <article class="hit" v-for="hit in hits" :key="hit.id"><small>RRF {{hit.score.toFixed(5)}}</small><b>{{hit.metadata?.label || hit.id}}</b><p>{{hit.metadata?.text}}</p></article>
 </div></main>`
}).mount('#app')
