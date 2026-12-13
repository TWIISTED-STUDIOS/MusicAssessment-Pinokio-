module.exports = {
  requires:{bundle:'ai'}, daemon:true,
  run:[
    {method:'shell.run',params:{
      path:'app', venv:'env', venv_python:'3.11',
      env:{PYTHONUNBUFFERED:'1',PYTHONUTF8:'1',OMP_NUM_THREADS:'6',OPENBLAS_NUM_THREADS:'2'},
      message:'python server.py',
      on:[{event:'/http:\\/\\/127\\.0\\.0\\.1:[0-9]+/',done:true}]
    }},
    {method:'local.set',params:{url:'{{input.event[0]}}'}}
  ]
}
