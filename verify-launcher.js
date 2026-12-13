// Smoke test the launcher contract without installing packages or running a shell.
const assert = require('node:assert/strict')
const app = require('./pinokio.js')
const start = require('./start.js')
const event = start.run[0].params.on[0].event
const url = 'http://127.0.0.1:51567'
assert.equal(new RegExp(event.slice(1,-1)).exec('INFO: Uvicorn running on '+url+' (Press CTRL+C to quit)')[0],url)
async function check(){
  const menu = (installed,script,address)=>app.menu({},{
    exists:()=>installed, running:name=>script===name, local:()=>({url:address})
  })
  assert.equal((await menu(false))[0].href,'install.js')
  assert.equal((await menu(true))[0].href,'start.js')
  assert.equal((await menu(false,'install.js'))[0].text,'Installing')
  assert.equal((await menu(true,'start.js'))[0].text,'Terminal')
  assert.equal((await menu(true,'start.js',url))[0].href,url)
  for (const f of ['install','update','check']) assert(require('./'+f+'.js').run.length)
  console.log('Pinokio launcher states passed')
}
check().catch(e=>{console.error(e);process.exitCode=1})
