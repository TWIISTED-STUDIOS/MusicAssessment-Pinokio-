module.exports = {
  requires: { bundle: 'ai' },
  run: [
    {when:"{{!exists('app/env')}}",method:'shell.run',params:{path:'app',message:'uv venv --python 3.11 env'}},
    {method:'shell.run',params:{
      path:'app', venv:'env', venv_python:'3.11',
      message:[
        'uv pip install torch==2.6.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124',
        'uv pip install -r requirements.txt',
        'python check.py --install'
      ]
    }}
  ]
}
