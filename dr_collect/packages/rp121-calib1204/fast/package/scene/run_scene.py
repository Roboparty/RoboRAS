"""Open this scene with posture camera updates; this script has no robot IO."""
import argparse, os
from pathlib import Path
os.environ.update(OMNI_KIT_ACCEPT_EULA='YES',ACCEPT_EULA='Y')
p=argparse.ArgumentParser();p.add_argument('--allow-unaccepted',action='store_true');p.add_argument('--headless',action='store_true');p.add_argument('--steps',type=int,default=0);p.add_argument('--gpu',type=int,default=0);a=p.parse_args()
root=Path(__file__).resolve().parent
cache=root.parent/'cache'/'optix';cache.mkdir(parents=True,exist_ok=True)
os.environ.setdefault('OPTIX_CACHE_PATH',str(cache))
from isaacsim import SimulationApp
app=SimulationApp(dict(headless=a.headless,active_gpu=a.gpu,physics_gpu=a.gpu,multi_gpu=False,width=1280,height=720))
try:
    import carb,omni.usd,omni.timeline
    from package_runtime import PackageRuntime
    carb.settings.get_settings().set_bool('/physics/updateToUsd',True)
    carb.settings.get_settings().set_bool('/physics/updateVelocitiesToUsd',True)
    assert omni.usd.get_context().open_stage(str(root/'scene.usdc'))
    for _ in range(12):app.update()
    runtime=PackageRuntime(omni.usd.get_context().get_stage(),root,allow_unaccepted=a.allow_unaccepted)
    runtime.update_cameras()
    print('RUNTIME_READY',root,flush=True)
    ticks=0
    while app.is_running():
        app.update();runtime.update_cameras();ticks+=1
        if a.steps and ticks>=a.steps:break
    print('RUNTIME_STEPS',ticks,flush=True)
finally:app.close()
