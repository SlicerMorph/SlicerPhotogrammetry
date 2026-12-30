#-----------------------------------------------------------------------------
set(MODULE_NAME ODM)

#-----------------------------------------------------------------------------
set(MODULE_PYTHON_SCRIPTS
  ${MODULE_NAME}.py
  ${MODULE_NAME}Lib/__init__.py
  ${MODULE_NAME}Lib/pipeline.py
  ${MODULE_NAME}Lib/jobs.py
  ${MODULE_NAME}Lib/odmpatches/blockjoin.py
  ${MODULE_NAME}Lib/odmpatches/blockjoin_patch.py
  ${MODULE_NAME}Lib/odmpatches/densethreads_patch.py
  ${MODULE_NAME}Lib/odmpatches/extraconfig_patch.py
  ${MODULE_NAME}Lib/odmpatches/facebudget_patch.py
  ${MODULE_NAME}Lib/odmpatches/featuremask_patch.py
  ${MODULE_NAME}Lib/odmpatches/fitbudget.py
  ${MODULE_NAME}Lib/odmpatches/fitbudget_patch.py
  ${MODULE_NAME}Lib/odmpatches/fusemem.py
  ${MODULE_NAME}Lib/odmpatches/fusemem_patch.py
  ${MODULE_NAME}Lib/odmpatches/gpucheck_patch.py
  ${MODULE_NAME}Lib/odmpatches/keepcameras_patch.py
  ${MODULE_NAME}Lib/odmpatches/keepresults.py
  ${MODULE_NAME}Lib/odmpatches/keepresults_patch.py
  ${MODULE_NAME}Lib/odmpatches/matchproc_patch.py
  ${MODULE_NAME}Lib/odmpatches/meshcell_helper.py
  ${MODULE_NAME}Lib/odmpatches/meshcell_patch.py
  ${MODULE_NAME}Lib/odmpatches/mirrorguard.py
  ${MODULE_NAME}Lib/odmpatches/mirrorguard_patch.py
  ${MODULE_NAME}Lib/odmpatches/objectcrop.py
  ${MODULE_NAME}Lib/odmpatches/objectcrop_patch.py
  ${MODULE_NAME}Lib/odmpatches/outliercache_patch.py
  ${MODULE_NAME}Lib/odmpatches/pointbudget.py
  ${MODULE_NAME}Lib/odmpatches/pointbudget_patch.py
  ${MODULE_NAME}Lib/odmpatches/poissonthreads_patch.py
  ${MODULE_NAME}Lib/odmpatches/poseguard.py
  ${MODULE_NAME}Lib/odmpatches/poseguard_patch.py
  ${MODULE_NAME}Lib/odmpatches/savematches_patch.py
  ${MODULE_NAME}Lib/odmpatches/taskoptions_patch.py
  ${MODULE_NAME}Lib/odmpatches/threadcap.py
  ${MODULE_NAME}Lib/odmpatches/undistortcap_patch.py
  ${MODULE_NAME}Lib/odmpatches/undistortproc_patch.py
  ${MODULE_NAME}Lib/scale.py
  ${MODULE_NAME}Lib/estimatejob.py
  ${MODULE_NAME}Lib/memory.py
  ${MODULE_NAME}Lib/scalecheck.py
  )

set(MODULE_PYTHON_RESOURCES
  Resources/Icons/${MODULE_NAME}.png
  Resources/requirements_${MODULE_NAME}.txt
  )

#-----------------------------------------------------------------------------
slicerMacroBuildScriptedModule(
  NAME ${MODULE_NAME}
  SCRIPTS ${MODULE_PYTHON_SCRIPTS}
  RESOURCES ${MODULE_PYTHON_RESOURCES}
  WITH_GENERIC_TESTS
  )
