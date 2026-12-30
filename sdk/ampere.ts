export interface Hit { id:string; score:number; metadata:Record<string,unknown>|null }
export class Ampere {
  constructor(private base:string,private tenant:string,private project:string,private token:string){}
  async send<T>(path:string,body?:unknown):Promise<T>{
    const response=await fetch(this.base+'/'+path,{method:body?'POST':'GET',redirect:'error',
      headers:{'Content-Type':'application/json','Authorization':'Bearer '+this.token,
        'X-Ampere-Tenant':this.tenant,'X-Gitlab-Project':this.project},
      body:body?JSON.stringify(body):undefined})
    if(!response.ok) throw new Error('HTTP '+response.status)
    return (await response.json()).result
  }
  search(text:string,k=5){return this.send<Hit[]>('search',{text,k})}
  upsert(items:unknown[]){return this.send<number>('vectors',{items})}
  graphify(graph:unknown){return this.send<number>('graphify',graph)}
}
