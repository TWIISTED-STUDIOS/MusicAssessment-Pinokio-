const meta = require('./pinokio.json')
module.exports = {
  ...meta, version: '3.7',
  menu: async (kernel, info) => {
    for (const [file, label] of [['install.js','Installing'],['update.js','Updating'],['check.js','Diagnostics']]) {
      if (info.running(file)) return [{default:true,text:label,icon:'fa-solid fa-terminal',href:file}]
    }
    const files = {text:'Projects & exports',icon:'fa-solid fa-folder-open',href:'data/projects',fs:'open'}
    if (info.running('start.js')) {
      const url = info.local('start.js')?.url
      const tabs = [{text:'Terminal',icon:'fa-solid fa-terminal',default:!url,href:'start.js'},files]
      if (url) tabs.unshift({default:true,text:'Open Web UI',icon:'fa-solid fa-wave-square',href:url})
      return tabs
    }
    const install={text:'Install',href:'install.js',icon:'fa-solid fa-plug',default:true}
    if (!info.exists('app/.installed') || !info.exists('app/env')) return [install]
    return [
      {text:'Start',default:true,href:'start.js',icon:'fa-solid fa-play'},
      files,
      {text:'Check GPU & dependencies',href:'check.js',icon:'fa-solid fa-microchip'},
      {text:'Update from GitHub',href:'update.js',icon:'fa-solid fa-rotate'},
      {...install,default:false,text:'Repair installation'}
    ]
  }
}
