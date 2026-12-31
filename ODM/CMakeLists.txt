#-----------------------------------------------------------------------------
set(MODULE_NAME ODM)

#-----------------------------------------------------------------------------
set(MODULE_PYTHON_SCRIPTS
  ${MODULE_NAME}.py
  ${MODULE_NAME}Lib/__init__.py
  ${MODULE_NAME}Lib/pipeline.py
  ${MODULE_NAME}Lib/jobs.py
  ${MODULE_NAME}Lib/rules/fitbudget.py
  ${MODULE_NAME}Lib/rules/fusemem.py
  ${MODULE_NAME}Lib/rules/objectcrop.py
  ${MODULE_NAME}Lib/rules/threadcap.py
  ${MODULE_NAME}Lib/scale.py
  ${MODULE_NAME}Lib/estimatejob.py
  ${MODULE_NAME}Lib/memory.py
  ${MODULE_NAME}Lib/scalecheck.py
  )

set(MODULE_PYTHON_RESOURCES
  Resources/Icons/${MODULE_NAME}.png
  Resources/requirements_${MODULE_NAME}.txt
  ${MODULE_NAME}Lib/memory_runs.json
  )

#-----------------------------------------------------------------------------
slicerMacroBuildScriptedModule(
  NAME ${MODULE_NAME}
  SCRIPTS ${MODULE_PYTHON_SCRIPTS}
  RESOURCES ${MODULE_PYTHON_RESOURCES}
  WITH_GENERIC_TESTS
  )
