/* eslint-disable unicorn/no-array-callback-reference */
/* eslint-disable @typescript-eslint/ban-ts-comment */
/* eslint-disable @typescript-eslint/prefer-nullish-coalescing */
/* eslint-disable @typescript-eslint/no-unnecessary-condition */
import * as THREE from 'three'
import {OrbitControls} from 'three/examples/jsm/controls/OrbitControls'
import TWEEN from '@tweenjs/tween.js'
import {EventEmitter} from 'eventemitter3'
import {
  addListenerToThreeObject,
  convertMousePositionToThreePosition,
  formatBaseInfo,
  get3dObjectBaseInfo,
  TextureCacheLoader,
  update3dObjectBaseInfo
} from './helper'
import type {Position, SpaceConfig, ThreeObjectBase, Vr360Events, Vr360Options} from './types'
import {spaceEventNames, SpaceManager} from './manager/space'
import type {SpaceEventName} from './manager/space'
import {BayesianGazePredictor} from './intelligent/bayesian-gaze-predictor'
import type {GazePrediction, BayesianGazePredictorOptions} from './intelligent/bayesian-gaze-predictor'
import {IntelligentPathPlanner} from './intelligent/path-planner'
import type {PathResult, PathStep, AutoCruiseOptions} from './intelligent/path-planner'
import {AdaptiveLODManager} from './intelligent/adaptive-lod'
import type {LODDecision, AdaptiveLODOptions} from './intelligent/adaptive-lod'
import {SensorFusionEngine, SensorType} from './intelligent/sensor-fusion'
import type {FusedState, SensorFusionOptions} from './intelligent/sensor-fusion'
import {ObstacleDetector} from './intelligent/obstacle-detector'
import type {SafetyAssessment, ObstacleDetectorOptions} from './intelligent/obstacle-detector'

export type Vr360EventName = keyof Vr360Events

/**
 * 继承的空间管理器事件列表
 */
const extendsSpaceEventNames = spaceEventNames.filter(eventName => !['switchSpace'].includes(eventName)) as Exclude<
  SpaceEventName,
  'switchSpace'
>[]

/**
 * vr360 的事件列表
 */
export const vr360EventNames: Vr360EventName[] = [...extendsSpaceEventNames, 'update', 'afterSwitchSpace']

export class Vr360 extends EventEmitter<Vr360Events> {
  /**
   * 销毁队列
   */
  private destroyTasks: (() => void)[] = []

  /**
   * 当前空间 id
   */
  private currentSpaceId = ''

  /**
   * 初始化空间 id
   */
  public initSpaceId?: string

  /**
   * texture 缓存器
   */
  private textureCacheLoader: TextureCacheLoader

  /**
   * 容器
   */
  public container: HTMLElement

  /**
   * 相机
   */
  public camera: THREE.PerspectiveCamera

  /**
   * 场景
   */
  public scene: THREE.Scene

  /**
   * 渲染器
   */
  public renderer: THREE.WebGLRenderer

  /**
   * 控制器
   */
  public controls: OrbitControls

  /**
   * 提示容器
   */
  public tipContainer?: HTMLElement

  /**
   * 空间管理器
   */
  public spaceManager: SpaceManager

  /**
   * 空间配置
   */
  public spacesConfig: SpaceConfig[]

  /**
   * 容器宽
   */
  public get containerWidth() {
    return this.container.clientWidth
  }

  /**
   * 容器高
   */
  public get containerHeight() {
    return this.container.clientHeight
  }

  constructor(options: Vr360Options) {
    super()
    const {container, tipContainer, initSpaceId, spacesConfig = []} = options

    this.textureCacheLoader = TextureCacheLoader.getInstance()
    this.container = container
    this.camera = this.createCamera()
    this.scene = this.createScene()
    this.renderer = this.createRenderer()
    this.updateContainerSize()
    this.controls = this.createControls()
    this.container.append(this.renderer.domElement)

    this.tipContainer = tipContainer
    this.spacesConfig = [...spacesConfig]
    this.initSpaceId = String(initSpaceId || '')

    // 为 mesh 添加事件支持
    addListenerToThreeObject(() => {
      return {
        camera: this.camera,
        scene: this.scene,
        renderer: this.renderer
      }
    })

    // 缓存所有纹理
    this.cacheAllTextures()

    // 创建空间管理器
    this.spaceManager = this.createSpaceManager()

    // 实例化空间
    this.updateSpacesConfig(this.spacesConfig)

    // 初始化切换到第一个空间
    // this.switchSpace(this.currentSpaceId)
  }

  /**
   * 一次性加载并配置里所有的纹理图片
   */
  public cacheAllTextures(): void {
    const urls = this.spacesConfig.reduce<string[]>((urls, spaceConfig) => {
      const {cubeSpaceTextureUrls} = spaceConfig
      return [...urls, ...Object.values(cubeSpaceTextureUrls)]
    }, [])
    this.textureCacheLoader.loadUrls(urls)
  }

  /**
   * 监听页面尺寸变化，更新画布尺寸
   * @returns 返回取消监听函数
   */
  public listenResize(): () => void {
    const resizeFn = () => {
      this.updateContainerSize()
    }
    window.addEventListener('resize', resizeFn)

    const remove = () => {
      window.removeEventListener('resize', resizeFn)
    }

    this.destroyTasks.push(remove)
    return remove
  }

  /**
   * 更新容器宽高
   */
  public updateContainerSize(): void {
    const width = this.containerWidth
    const height = this.containerHeight

    if (this.camera) {
      this.camera.aspect = width / height
      this.camera.updateProjectionMatrix()
    }

    if (this.renderer) {
      this.renderer.setSize(width, height)
    }
  }

  /**
   * 更新 spacesConfig
   * @param newSpacesConfig 新的空间配置
   */
  public updateSpacesConfig(newSpacesConfig: SpaceConfig[]): void {
    const oldSpacesConfig = this.spacesConfig

    const newSpacesIds = new Set<string>()
    newSpacesConfig.map(spaceConfig => {
      // 如果空间已经存在，则更新空间配置，否则创建空间
      this.spaceManager.update(spaceConfig) ?? this.spaceManager.create(spaceConfig)
      newSpacesIds.add(String(spaceConfig.id))
    })

    oldSpacesConfig.map(spaceConfig => {
      // 删掉旧的空间
      if (!newSpacesIds.has(String(spaceConfig.id))) {
        this.spaceManager.remove(String(spaceConfig.id))
      }
    })

    this.spacesConfig = [...newSpacesConfig]

    // 如果当前空间不存在，则切换到另一个空间
    if (!this.currentSpaceId || !newSpacesIds.has(this.currentSpaceId)) {
      // 默认空间 id
      const defaultSpaceId = String(newSpacesConfig[0].id || '')

      // 要跳转的空间 id
      const switchSpaceId =
        !this.currentSpaceId && this.initSpaceId ? this.initSpaceId || defaultSpaceId : defaultSpaceId

      this.switchSpace(switchSpaceId)
    }
  }

  /**
   * 切换空间
   * @param id 空间 id
   * @param clickPosition 点击切换的位置，如果提高则会自动计算过渡动画
   */
  public switchSpace(id: string, clickPosition?: THREE.Vector3): void {
    const targetSpaceId = String(id)

    // 相同的房间就不执行跳转了
    if (this.currentSpaceId === targetSpaceId || !targetSpaceId) return

    const spaceGroup = this.spaceManager.find(targetSpaceId)

    // 找不到空间 id 相关的空间组，不执行跳转
    if (!spaceGroup) return

    // 找到空间组，但是挂载的信息丢失了，抛错
    if (!spaceGroup.userData.spaceConfig) throw new Error('vr360: spaceConfig 不存在')

    this.currentSpaceId = targetSpaceId

    const spaceConfig = spaceGroup.userData.spaceConfig as SpaceConfig
    const {camera} = spaceConfig

    // 添加目标空间进场景
    if (!this.scene.children.includes(spaceGroup)) {
      this.scene.add(spaceGroup)
    }

    // 从场景里移除其它空间
    this.scene.children.forEach(child => {
      if (child instanceof THREE.Group && child.userData.type === 'spaceGroup' && child !== spaceGroup) {
        this.scene.remove(child)
      }
    })

    // 场景动画结束时，添加小标签和白点
    const handleCompleteTween = () => {
      // 触发切换空间完成事件
      this.emit('afterSwitchSpace', {spaceConfig: spaceConfig})
    }

    // 下一个镜头的信息
    const nextCameraInfo = formatBaseInfo(camera)

    if (clickPosition) {
      // 当前相机的信息
      const currentCameraInfo: ThreeObjectBase = {
        ...get3dObjectBaseInfo(this.camera),
        position: {
          x: nextCameraInfo.position.x - (clickPosition.x - this.camera.position.x),
          y: nextCameraInfo.position.y - (clickPosition.y - this.camera.position.y),
          z: nextCameraInfo.position.z - (clickPosition.z - this.camera.position.z)
        }
      }

      // 用 tween.js 添加镜头切换动画
      new TWEEN.Tween(currentCameraInfo)
        .to(nextCameraInfo, 500)
        .onUpdate(cameraInfo => {
          update3dObjectBaseInfo(this.camera, cameraInfo)
        })
        .easing(TWEEN.Easing.Linear.None)
        .start()
        .onComplete(() => {
          handleCompleteTween()
        })
    } else {
      update3dObjectBaseInfo(this.camera, nextCameraInfo)
      handleCompleteTween()
    }
  }

  /**
   * 渲染
   */
  public render(): void {
    requestAnimationFrame(this.render.bind(this))
    this.controls.update()
    this.handleUpdate()
    TWEEN.update()
  }

  /**
   * 每次渲染更新时执行一些东西
   */
  private handleUpdate(): void {
    this.emit('update')
    this.renderer.render(this.scene, this.camera)
  }

  /**
   * 创建场景
   * @returns 返回场景
   */
  private createScene(): THREE.Scene {
    const scene = new THREE.Scene()

    this.destroyTasks.push(() => {
      scene.remove(...scene.children)
    })

    return scene
  }

  /**
   * 创建相机
   * @returns 返回相机
   */
  private createCamera(): THREE.PerspectiveCamera {
    const camera = new THREE.PerspectiveCamera(75, this.containerWidth / this.containerHeight, 0.01, 10_000)
    camera.position.set(0, 0, 0)

    return camera
  }

  /**
   * 创建 renderer 渲染器
   * @returns 返回渲染器
   */
  private createRenderer(): THREE.WebGLRenderer {
    const renderer = new THREE.WebGLRenderer({
      antialias: true,
      alpha: true
    })
    renderer.setClearColor(0xff_ff_ff, 0)
    renderer.setPixelRatio(window.devicePixelRatio)
    renderer.setSize(this.containerWidth, this.containerHeight)

    this.destroyTasks.push(() => {
      renderer.dispose()
      renderer.forceContextLoss()
      renderer.domElement.remove()
    })

    return renderer
  }

  /**
   * 创建控制器
   * @returns 返回控制器
   */
  private createControls(): OrbitControls {
    const controls = new OrbitControls(this.camera, this.renderer.domElement)
    controls.listenToKeyEvents(window)
    controls.autoRotate = false
    controls.autoRotateSpeed = 0.5
    controls.enableZoom = false
    controls.enableDamping = true
    controls.enablePan = true
    controls.enableRotate = true
    controls.rotateSpeed = 0.5
    controls.minDistance = 1
    controls.maxDistance = 100
    // controls.maxPolarAngle = Math.PI / 2
    // controls.screenSpacePanning = false

    // 控制器初始化位置为相机看到的位置
    controls.target = new THREE.Vector3(0, 0, 1)
    controls.update()

    this.destroyTasks.push(() => {
      controls.dispose()
    })

    return controls
  }

  /**
   * 创建空间管理器
   */
  private createSpaceManager(): SpaceManager {
    const spaceManager = new SpaceManager({
      container: this.container,
      camera: this.camera,
      scene: this.scene,
      renderer: this.renderer,
      tipContainer: this.tipContainer,
      textureCacheLoader: this.textureCacheLoader,
      parent: this.scene
    })

    // 空间事件继承
    extendsSpaceEventNames.forEach(eventName => {
      spaceManager.on(eventName, e => {
        // @ts-ignore
        this.emit(eventName, e)
      })
    })

    // 特殊处理
    spaceManager.on('switchSpace', e => {
      this.switchSpace(e.targetSpaceId, e.clickPosition)
    })

    return spaceManager
  }

  /**
   * 把鼠标 x、y坐标转换为画布内的三维坐标
   * @param x 鼠标 x 坐标
   * @param y 鼠标 y 坐标
   * @returns 返回三维坐标
   */
  public getPositionFromMouseXY(x: number, y: number): Position {
    return convertMousePositionToThreePosition({
      mouseX: x,
      mouseY: y,
      getDeps: () => ({
        camera: this.camera,
        renderer: this.renderer,
        scene: this.scene
      })
    })
  }

  // ============= 智能驾驶模块 =============

  /**
   * 贝叶斯视角预测器
   */
  public gazePredictor?: BayesianGazePredictor

  /**
   * 智能路径规划器
   */
  public pathPlanner?: IntelligentPathPlanner

  /**
   * 自适应 LOD 管理器
   */
  public lodManager?: AdaptiveLODManager

  /**
   * 传感器融合引擎
   */
  public sensorFusion?: SensorFusionEngine

  /**
   * 障碍物检测器
   */
  public obstacleDetector?: ObstacleDetector

  /**
   * 初始化智能驾驶模块
   * @param options 各模块配置
   */
  public initIntelligentDriving(options: {
    gazePredictor?: BayesianGazePredictorOptions
    pathPlanner?: boolean
    adaptiveLOD?: AdaptiveLODOptions
    sensorFusion?: SensorFusionOptions
    obstacleDetector?: ObstacleDetectorOptions
  } = {}): void {
    // 1. 贝叶斯视角预测器
    this.gazePredictor = new BayesianGazePredictor(options.gazePredictor)

    // 2. 智能路径规划器
    if (options.pathPlanner !== false) {
      this.pathPlanner = new IntelligentPathPlanner()
      this.pathPlanner.buildGraph(this.spacesConfig)
    }

    // 3. 自适应 LOD 管理器
    this.lodManager = new AdaptiveLODManager(options.adaptiveLOD)

    // 4. 传感器融合引擎
    this.sensorFusion = new SensorFusionEngine(options.sensorFusion)

    // 5. 障碍物检测器
    this.obstacleDetector = new ObstacleDetector(options.obstacleDetector)

    // 注入渲染循环钩子
    this.on('update', () => {
      this.intelligentUpdate()
    })

    // 监听空间切换，更新路径规划器访问记录
    this.on('afterSwitchSpace', e => {
      this.pathPlanner?.recordVisit(e.spaceConfig.id)
    })
  }

  /**
   * 每帧智能驾驶更新
   */
  private intelligentUpdate(): void {
    if (!this.gazePredictor) return

    // 从相机获取当前视角
    const spherical = new THREE.Spherical().setFromVector3(
      new THREE.Vector3(0, 0, -1).applyQuaternion(this.camera.quaternion)
    )
    const yaw = spherical.theta
    const pitch = Math.PI / 2 - spherical.phi
    const now = performance.now()

    // 喂入贝叶斯预测器
    this.gazePredictor.observe({yaw, pitch, timestamp: now})

    // 喂入传感器融合
    if (this.sensorFusion) {
      this.sensorFusion.processSensorReading({
        type: SensorType.MOUSE,
        yaw,
        pitch,
        timestamp: now,
        reliability: 0.95
      })
    }

    // 更新 LOD 管理器帧率监控
    this.lodManager?.tick()

    // 更新障碍物热力图
    this.obstacleDetector?.updateHeatmap(yaw, pitch)
  }

  /**
   * 获取贝叶斯视角预测结果
   * @param horizonMs 预测未来多少毫秒
   * @returns 预测结果
   */
  public predictGaze(horizonMs?: number): GazePrediction | undefined {
    return this.gazePredictor?.predict(horizonMs)
  }

  /**
   * 获取自适应 LOD 决策
   * @returns LOD 决策结果
   */
  public getLODDecision(): LODDecision | undefined {
    const prediction = this.gazePredictor?.predict()
    if (!prediction || !this.lodManager) return undefined
    return this.lodManager.decide(prediction.attentionDistribution)
  }

  /**
   * A* 智能路径搜索
   * @param targetSpaceId 目标空间 ID
   * @returns 最优路径
   */
  public findSmartPath(targetSpaceId: string): PathResult | undefined {
    if (!this.pathPlanner) return undefined
    return this.pathPlanner.findPath(this.currentSpaceId, targetSpaceId)
  }

  /**
   * 按最优路径自动导航到目标空间
   * @param targetSpaceId 目标空间 ID
   * @param stayDuration 每个中间空间停留时间（ms）
   */
  public navigateTo(targetSpaceId: string, stayDuration = 2000): void {
    const result = this.findSmartPath(targetSpaceId)
    if (!result?.found || result.steps.length === 0) return

    let stepIndex = 0
    const executeStep = () => {
      if (stepIndex >= result.steps.length) return
      const step = result.steps[stepIndex]
      this.switchSpace(step.toSpaceId)
      stepIndex++
      if (stepIndex < result.steps.length) {
        setTimeout(executeStep, stayDuration)
      }
    }
    executeStep()
  }

  /**
   * 开始自动巡航（遍历所有可达空间）
   * @param options 巡航配置
   */
  public startAutoCruise(options?: AutoCruiseOptions): void {
    this.pathPlanner?.startAutoCruise(
      this.currentSpaceId,
      (step: PathStep) => {
        this.switchSpace(step.toSpaceId)
      },
      options
    )
  }

  /**
   * 停止自动巡航
   */
  public stopAutoCruise(): void {
    this.pathPlanner?.stopAutoCruise()
  }

  /**
   * 执行障碍物扫描
   */
  public scanObstacles() {
    return this.obstacleDetector?.scan(this.camera, this.scene)
  }

  /**
   * 获取安全评估
   */
  public assessSafety(): SafetyAssessment | undefined {
    return this.obstacleDetector?.assessSafety()
  }

  /**
   * 获取传感器融合状态
   */
  public getFusedState(): FusedState | undefined {
    return this.sensorFusion?.getCurrentState()
  }

  /**
   * 获取注意力热力图 Canvas
   */
  public getHeatmapCanvas(width?: number, height?: number): HTMLCanvasElement | undefined {
    return this.obstacleDetector?.renderHeatmapToCanvas(width, height)
  }

  /**
   * 销毁实例
   */
  public destroy(): void {
    this.gazePredictor?.reset()
    this.pathPlanner?.destroy()
    this.lodManager?.reset()
    this.sensorFusion?.destroy()
    this.obstacleDetector?.destroy()
    this.destroyTasks.forEach(task => task())
    this.removeAllListeners()
  }
}
