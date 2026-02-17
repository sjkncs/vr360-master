<template>
  <div class="dashboard" :class="{ collapsed: isCollapsed }">
    <div class="dashboard-toggle" @click="isCollapsed = !isCollapsed">
      {{ isCollapsed ? '▶ 智能驾驶面板' : '◀ 收起' }}
    </div>

    <div v-if="!isCollapsed" class="dashboard-content">
      <h2 class="dashboard-title">🚗 智能驾驶控制面板</h2>

      <!-- 贝叶斯视角预测 -->
      <section class="panel">
        <h3 class="panel-title">📊 贝叶斯视角预测</h3>
        <div class="data-grid">
          <div class="data-item">
            <span class="label">预测 Yaw</span>
            <span class="value">{{ gazePrediction?.yaw?.toFixed(3) ?? '--' }} rad</span>
          </div>
          <div class="data-item">
            <span class="label">预测 Pitch</span>
            <span class="value">{{ gazePrediction?.pitch?.toFixed(3) ?? '--' }} rad</span>
          </div>
          <div class="data-item">
            <span class="label">不确定性 σ_yaw</span>
            <span class="value">{{ gazePrediction?.uncertaintyYaw?.toFixed(3) ?? '--' }}</span>
          </div>
          <div class="data-item">
            <span class="label">不确定性 σ_pitch</span>
            <span class="value">{{ gazePrediction?.uncertaintyPitch?.toFixed(3) ?? '--' }}</span>
          </div>
          <div class="data-item highlight">
            <span class="label">置信度</span>
            <span class="value">{{ ((gazePrediction?.confidence ?? 0) * 100).toFixed(1) }}%</span>
          </div>
        </div>

        <!-- 注意力分布条 -->
        <div class="attention-bars" v-if="gazePrediction">
          <div class="bar-label">注意力概率分布</div>
          <div
            v-for="(value, key) in gazePrediction.attentionDistribution"
            :key="key"
            class="attention-bar-row"
          >
            <span class="bar-name">{{ faceNameMap[key] || key }}</span>
            <div class="bar-track">
              <div
                class="bar-fill"
                :style="{
                  width: (value * 100) + '%',
                  backgroundColor: getAttentionColor(value)
                }"
              ></div>
            </div>
            <span class="bar-value">{{ (value * 100).toFixed(1) }}%</span>
          </div>
        </div>
      </section>

      <!-- LOD 决策 -->
      <section class="panel">
        <h3 class="panel-title">🖼️ 自适应 LOD 渲染</h3>
        <div v-if="lodDecision" class="data-grid">
          <div class="data-item" v-for="(level, face) in lodDecision.faceLevels" :key="face">
            <span class="label">{{ faceNameMap[face] || face }}</span>
            <span class="value" :class="'lod-' + level">{{ level }}</span>
          </div>
          <div class="data-item highlight">
            <span class="label">带宽节省</span>
            <span class="value green">{{ (lodDecision.bandwidthSaving * 100).toFixed(1) }}%</span>
          </div>
          <div class="data-item highlight">
            <span class="label">GPU 内存节省</span>
            <span class="value green">{{ (lodDecision.gpuMemorySaving * 100).toFixed(1) }}%</span>
          </div>
          <div class="data-item">
            <span class="label">帧率</span>
            <span class="value">{{ lodDecision.currentFps.toFixed(0) }} FPS</span>
          </div>
          <div class="data-item">
            <span class="label">性能评分</span>
            <span class="value">{{ lodDecision.performanceScore.toFixed(0) }}/100</span>
          </div>
        </div>
      </section>

      <!-- 传感器融合 -->
      <section class="panel">
        <h3 class="panel-title">🔀 卡尔曼传感器融合</h3>
        <div v-if="fusedState" class="data-grid">
          <div class="data-item">
            <span class="label">融合 Yaw</span>
            <span class="value">{{ fusedState.yaw.toFixed(3) }} rad</span>
          </div>
          <div class="data-item">
            <span class="label">融合 Pitch</span>
            <span class="value">{{ fusedState.pitch.toFixed(3) }} rad</span>
          </div>
          <div class="data-item">
            <span class="label">角速度 ω_yaw</span>
            <span class="value">{{ fusedState.yawRate.toFixed(4) }} rad/s</span>
          </div>
          <div class="data-item">
            <span class="label">角速度 ω_pitch</span>
            <span class="value">{{ fusedState.pitchRate.toFixed(4) }} rad/s</span>
          </div>
        </div>
      </section>

      <!-- 路径规划 -->
      <section class="panel">
        <h3 class="panel-title">🗺️ A* 智能路径规划</h3>
        <div class="data-grid">
          <div class="data-item">
            <span class="label">图节点数</span>
            <span class="value">{{ graphStats?.nodeCount ?? '--' }}</span>
          </div>
          <div class="data-item">
            <span class="label">图边数</span>
            <span class="value">{{ graphStats?.edgeCount ?? '--' }}</span>
          </div>
          <div class="data-item">
            <span class="label">连通性</span>
            <span class="value" :class="graphStats?.isConnected ? 'green' : 'red'">
              {{ graphStats?.isConnected ? '✓ 全连通' : '✗ 非全连通' }}
            </span>
          </div>
        </div>

        <div class="action-row">
          <button class="btn btn-primary" @click="startCruise" :disabled="isCruising">
            {{ isCruising ? '巡航中...' : '🚀 开始自动巡航' }}
          </button>
          <button class="btn btn-danger" @click="stopCruise" :disabled="!isCruising">
            ⏹ 停止巡航
          </button>
        </div>

        <div v-if="lastPathResult" class="path-display">
          <div class="bar-label">最近路径规划</div>
          <div class="path-nodes">
            <span v-for="(nodeId, idx) in lastPathResult.path" :key="nodeId" class="path-node">
              {{ nodeId }}
              <span v-if="idx < lastPathResult.path.length - 1" class="path-arrow">→</span>
            </span>
          </div>
          <div class="data-item">
            <span class="label">总代价</span>
            <span class="value">{{ lastPathResult.totalCost.toFixed(2) }}</span>
          </div>
        </div>
      </section>

      <!-- 热力图 -->
      <section class="panel">
        <h3 class="panel-title">🔥 注意力热力图</h3>
        <div ref="heatmapContainer" class="heatmap-container"></div>
        <button class="btn btn-secondary" @click="updateHeatmap">刷新热力图</button>
      </section>
    </div>
  </div>
</template>

<script setup lang="ts">
import {ref, onMounted, onBeforeUnmount, watch} from 'vue'
import type {Vr360} from '@nicepkg/vr360-core'
import type {GazePrediction, LODDecision, FusedState, PathResult} from '@nicepkg/vr360-core'

const props = defineProps<{
  vr360Instance?: InstanceType<typeof Vr360>
}>()

const isCollapsed = ref(false)

// 数据状态
const gazePrediction = ref<GazePrediction>()
const lodDecision = ref<LODDecision>()
const fusedState = ref<FusedState>()
const graphStats = ref<{nodeCount: number; edgeCount: number; avgDegree: number; isConnected: boolean}>()
const lastPathResult = ref<PathResult>()
const isCruising = ref(false)
const heatmapContainer = ref<HTMLElement>()

// 面方向名称映射
const faceNameMap: Record<string, string> = {
  front: '前方',
  back: '后方',
  left: '左方',
  right: '右方',
  up: '上方',
  down: '下方'
}

// 更新定时器
let updateTimer: ReturnType<typeof setInterval> | null = null

function getAttentionColor(value: number): string {
  if (value > 0.4) return '#ef4444'
  if (value > 0.25) return '#f97316'
  if (value > 0.15) return '#eab308'
  if (value > 0.08) return '#22c55e'
  return '#3b82f6'
}

function updateDashboard() {
  const vr = props.vr360Instance
  if (!vr) return

  gazePrediction.value = vr.predictGaze()
  lodDecision.value = vr.getLODDecision()
  fusedState.value = vr.getFusedState()

  if (vr.pathPlanner) {
    graphStats.value = vr.pathPlanner.getGraphStats()
    const cruise = vr.pathPlanner.getCruiseStatus()
    isCruising.value = cruise.isCruising
  }
}

function updateHeatmap() {
  const vr = props.vr360Instance
  if (!vr || !heatmapContainer.value) return

  const canvas = vr.getHeatmapCanvas(360, 180)
  if (canvas) {
    canvas.style.width = '100%'
    canvas.style.height = 'auto'
    canvas.style.borderRadius = '4px'
    heatmapContainer.value.innerHTML = ''
    heatmapContainer.value.appendChild(canvas)
  }
}

function startCruise() {
  const vr = props.vr360Instance
  if (!vr) return
  vr.startAutoCruise({stayDuration: 4000, loop: true, speedFactor: 1.0})
  isCruising.value = true
}

function stopCruise() {
  const vr = props.vr360Instance
  if (!vr) return
  vr.stopAutoCruise()
  isCruising.value = false
}

watch(
  () => props.vr360Instance,
  (vr) => {
    if (vr) {
      // 初始化智能驾驶模块
      vr.initIntelligentDriving({
        gazePredictor: {
          noiseVariance: 0.05,
          basisOrder: 3,
          historyWindowSize: 100,
          predictionHorizon: 200,
          minObservations: 5
        },
        pathPlanner: true,
        adaptiveLOD: {targetFps: 60, switchCooldown: 300},
        sensorFusion: {processNoise: 0.01, measurementNoise: 0.1},
        obstacleDetector: {heatmapResolution: 36, gazeDecayFactor: 0.98}
      })

      // 启动定时更新
      updateTimer = setInterval(updateDashboard, 200) // 5Hz 更新仪表盘
    }
  },
  {immediate: true}
)

onMounted(() => {
  // 延迟初始化热力图
  setTimeout(updateHeatmap, 2000)
  // 定期更新热力图
  setInterval(updateHeatmap, 5000)
})

onBeforeUnmount(() => {
  if (updateTimer) clearInterval(updateTimer)
})
</script>

<style scoped>
.dashboard {
  position: fixed;
  right: 0;
  top: 0;
  width: 340px;
  height: 100vh;
  background: rgba(15, 23, 42, 0.92);
  backdrop-filter: blur(12px);
  color: #e2e8f0;
  font-family: 'Menlo', 'Monaco', 'Courier New', monospace;
  font-size: 12px;
  overflow-y: auto;
  z-index: 1000;
  transition: width 0.3s ease;
  border-left: 1px solid rgba(100, 116, 139, 0.3);
}

.dashboard.collapsed {
  width: 140px;
  background: rgba(15, 23, 42, 0.7);
}

.dashboard-toggle {
  padding: 8px 12px;
  cursor: pointer;
  background: rgba(59, 130, 246, 0.2);
  border-bottom: 1px solid rgba(100, 116, 139, 0.2);
  text-align: center;
  font-weight: bold;
  color: #60a5fa;
  user-select: none;
}

.dashboard-toggle:hover {
  background: rgba(59, 130, 246, 0.3);
}

.dashboard-content {
  padding: 8px;
}

.dashboard-title {
  font-size: 14px;
  font-weight: bold;
  padding: 6px 4px;
  margin: 0 0 8px 0;
  color: #f1f5f9;
  border-bottom: 1px solid rgba(100, 116, 139, 0.3);
}

.panel {
  margin-bottom: 12px;
  padding: 8px;
  background: rgba(30, 41, 59, 0.6);
  border-radius: 6px;
  border: 1px solid rgba(100, 116, 139, 0.15);
}

.panel-title {
  font-size: 12px;
  font-weight: bold;
  color: #93c5fd;
  margin: 0 0 8px 0;
  padding-bottom: 4px;
  border-bottom: 1px solid rgba(100, 116, 139, 0.15);
}

.data-grid {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 4px;
}

.data-item {
  display: flex;
  justify-content: space-between;
  align-items: center;
  padding: 3px 6px;
  background: rgba(15, 23, 42, 0.4);
  border-radius: 3px;
}

.data-item.highlight {
  grid-column: 1 / -1;
  background: rgba(59, 130, 246, 0.1);
  border: 1px solid rgba(59, 130, 246, 0.2);
}

.label {
  color: #94a3b8;
  font-size: 10px;
}

.value {
  color: #e2e8f0;
  font-weight: bold;
  font-size: 11px;
}

.value.green { color: #4ade80; }
.value.red { color: #f87171; }

.lod-high { color: #4ade80; }
.lod-medium { color: #facc15; }
.lod-low { color: #fb923c; }
.lod-thumbnail { color: #f87171; }

.attention-bars {
  margin-top: 8px;
}

.bar-label {
  font-size: 10px;
  color: #94a3b8;
  margin-bottom: 4px;
}

.attention-bar-row {
  display: flex;
  align-items: center;
  gap: 6px;
  margin-bottom: 3px;
}

.bar-name {
  width: 28px;
  font-size: 10px;
  color: #94a3b8;
  text-align: right;
}

.bar-track {
  flex: 1;
  height: 10px;
  background: rgba(15, 23, 42, 0.6);
  border-radius: 5px;
  overflow: hidden;
}

.bar-fill {
  height: 100%;
  border-radius: 5px;
  transition: width 0.3s ease;
  min-width: 2px;
}

.bar-value {
  width: 38px;
  font-size: 10px;
  color: #cbd5e1;
  text-align: right;
}

.action-row {
  display: flex;
  gap: 6px;
  margin-top: 8px;
}

.btn {
  flex: 1;
  padding: 6px 8px;
  border: none;
  border-radius: 4px;
  cursor: pointer;
  font-size: 11px;
  font-weight: bold;
  transition: all 0.2s;
}

.btn:disabled {
  opacity: 0.5;
  cursor: not-allowed;
}

.btn-primary {
  background: #3b82f6;
  color: white;
}

.btn-primary:hover:not(:disabled) {
  background: #2563eb;
}

.btn-danger {
  background: #ef4444;
  color: white;
}

.btn-danger:hover:not(:disabled) {
  background: #dc2626;
}

.btn-secondary {
  background: rgba(100, 116, 139, 0.3);
  color: #e2e8f0;
  width: 100%;
  margin-top: 6px;
}

.btn-secondary:hover {
  background: rgba(100, 116, 139, 0.5);
}

.path-display {
  margin-top: 8px;
  padding: 6px;
  background: rgba(15, 23, 42, 0.4);
  border-radius: 4px;
}

.path-nodes {
  display: flex;
  flex-wrap: wrap;
  gap: 2px;
  margin-bottom: 4px;
}

.path-node {
  color: #60a5fa;
  font-size: 10px;
}

.path-arrow {
  color: #64748b;
  margin: 0 2px;
}

.heatmap-container {
  min-height: 60px;
  background: rgba(15, 23, 42, 0.4);
  border-radius: 4px;
  overflow: hidden;
  margin-bottom: 6px;
}

/* 滚动条美化 */
.dashboard::-webkit-scrollbar {
  width: 4px;
}

.dashboard::-webkit-scrollbar-track {
  background: transparent;
}

.dashboard::-webkit-scrollbar-thumb {
  background: rgba(100, 116, 139, 0.4);
  border-radius: 2px;
}
</style>
