import { lazy, Suspense, useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  ArrowLeft,
  Camera,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  Columns2,
  Crosshair,
  Download,
  Eye,
  FileJson,
  Globe,
  Grid3x3,
  Layers,
  Loader2,
  Map as MapIcon,
  Mountain,
  Play,
  RefreshCw,
  Search,
  Sparkles,
  Upload,
  X,
} from 'lucide-react';
import {
  ApiError,
  cancelJob,
  getApiBaseUrl,
  getImagePreviewUrl,
  getJobResults,
  getJobStatus,
  listImages,
  listJobs,
  startProcessingJob,
  uploadImage,
} from './api/client';
import { ApiConfigModal } from './components/ApiConfigModal';
import { CameraCaptureModal } from './components/CameraCaptureModal';
import { CoverHeroPage } from './components/CoverHeroPage';
import { PwaInstallPrompt } from './components/PwaInstallPrompt';
import {
  fetchGeminiStatus,
  InspectionPanel,
  LandingAdvisorPanel,
  LayerControls,
  LeafletMapCanvas,
  OrbitalMoonCanvas,
  requestLandingAdvice,
  ThresholdControlsPanel,
  updateJobThresholds,
  type OrbitalPin,
} from '../features/map';
import {
  hasReliableGsd,
} from '../features/map/missionTools';
import type {
  DetectionWithGeo,
  FootprintProbe,
  ImageAdjustments,
  LandingAdvisoryPayload,
  MapLayerState,
  SelectedMapFeature,
  ThresholdRecalcPayload,
} from '../features/map/types';
import type {
  GeminiStatus,
  ImageMetadata,
  JobResultsResponse,
  JobStatusResponse,
  LandingAdvice,
  LandingCandidate,
  RiskClass,
  RiskGrid,
  ThresholdProfile,
} from './types/contracts';

const TerrainContext3D = lazy(() =>
  import('../features/map/TerrainContext3D').then((m) => ({ default: m.TerrainContext3D })),
);

type ViewMode = '3d_orbit' | '3d_surface' | '2d_map';
type HudTab = 'overview' | 'input' | 'thresholds' | 'inspector';
type InspectorSubTab = 'landing' | 'layers' | 'boulders';

interface StoredManifestTemplate {
  gsd_x_m_per_px: number | null;
  gsd_y_m_per_px: number | null;
  coverage: 'valid' | 'partial' | 'missing';
  coordinate_frame: 'image_px' | 'lunar_local_m';
  image_to_lunar: ImageMetadata['image_to_lunar'];
  sourceName: string;
}

const MANIFEST_STORAGE_KEY = 'moonsafe.stored_manifest_v1';

const DEFAULT_STORED_MANIFEST: StoredManifestTemplate = {
  gsd_x_m_per_px: 0.5,
  gsd_y_m_per_px: 0.5,
  coverage: 'valid',
  coordinate_frame: 'image_px',
  image_to_lunar: null,
  sourceName: 'Auto-manifest (0.50 m/px · valid)',
};

function loadStoredManifest(): StoredManifestTemplate {
  try {
    const raw = window.localStorage.getItem(MANIFEST_STORAGE_KEY);
    if (!raw) return DEFAULT_STORED_MANIFEST;
    const parsed = JSON.parse(raw) as Partial<StoredManifestTemplate>;
    return {
      gsd_x_m_per_px:
        typeof parsed.gsd_x_m_per_px === 'number' && parsed.gsd_x_m_per_px > 0
          ? parsed.gsd_x_m_per_px
          : 0.5,
      gsd_y_m_per_px:
        typeof parsed.gsd_y_m_per_px === 'number' && parsed.gsd_y_m_per_px > 0
          ? parsed.gsd_y_m_per_px
          : 0.5,
      coverage:
        parsed.coverage === 'valid' || parsed.coverage === 'partial' || parsed.coverage === 'missing'
          ? parsed.coverage
          : 'valid',
      coordinate_frame:
        parsed.coordinate_frame === 'lunar_local_m' ? 'lunar_local_m' : 'image_px',
      image_to_lunar: parsed.image_to_lunar ?? null,
      sourceName: parsed.sourceName || 'Saved manifest template',
    };
  } catch {
    return DEFAULT_STORED_MANIFEST;
  }
}

interface PresetRegion {
  id: string;
  name: string;
  product: string;
  coordsLabel: string;
  tag: string;
  latDeg: number;
  lonDeg: number;
  description: string;
}

const ORBITAL_SAMPLE_REGIONS: PresetRegion[] = [
  {
    id: 'mare_tranquillitatis',
    name: 'Mare Tranquillitatis',
    product: 'M183717830LC',
    coordsLabel: '1.5°N / 23.5°E · 0.50 m/px NAC',
    tag: 'BASALT MARE',
    latDeg: 1.5,
    lonDeg: 23.5,
    description:
      'Basaltic mare plain sample raster with small impact craters and scattered ejecta blocks. Ready for YOLO boulder + Gemini terrain screening.',
  },
  {
    id: 'south_pole_rim',
    name: 'South Pole Crater Rim',
    product: 'M139481022RC',
    coordsLabel: '88.7°S / 124.2°E · 0.50 m/px NAC',
    tag: 'HIGHLAND RIM',
    latDeg: -68.0,
    lonDeg: 35.0,
    description:
      'Low sun-angle polar highland ridge with long crater shadows and steep slope hazards requiring Gemini macro-relief vetting.',
  },
  {
    id: 'tycho_ejecta',
    name: 'Tycho Ejecta Blanket',
    product: 'M104672891LE',
    coordsLabel: '43.3°S / 11.2°W · 0.50 m/px NAC',
    tag: 'EJECTA FIELD',
    latDeg: -43.3,
    lonDeg: -11.2,
    description:
      'Dense secondary crater and angular boulder field from recent impact ejecta. Tests both YOLO rock density and pad clearance.',
  },
];

const DEFAULT_ADJUSTMENTS: ImageAdjustments = {
  contrast: 100,
  brightness: 100,
  invert: false,
};

function downloadJson(filename: string, payload: unknown) {
  const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export function App() {
  const [showCover, setShowCover] = useState(true);
  const [viewMode, setViewMode] = useState<ViewMode>('3d_orbit');
  const [hudTab, setHudTab] = useState<HudTab>('overview');
  const [inspectorSubTab, setInspectorSubTab] = useState<InspectorSubTab>('landing');
  const [railVisible, setRailVisible] = useState(true);
  const [navGuideOpen, setNavGuideOpen] = useState(true);
  const [searchOpen, setSearchOpen] = useState(false);
  const [searchQuery, setSearchQuery] = useState('');
  const [apiModalOpen, setApiModalOpen] = useState(false);
  const [cameraOpen, setCameraOpen] = useState(false);

  const [apiConnected, setApiConnected] = useState<boolean | null>(null);
  const [geminiStatus, setGeminiStatus] = useState<GeminiStatus | null>(null);
  const [images, setImages] = useState<ImageMetadata[]>([]);
  const [jobs, setJobs] = useState<JobStatusResponse[]>([]);
  const [selectedImageId, setSelectedImageId] = useState<string | null>(null);
  const [activeRegionId, setActiveRegionId] = useState<string>(ORBITAL_SAMPLE_REGIONS[0].id);
  const [selectedProfile, setSelectedProfile] = useState<ThresholdProfile>('lander');

  const [activeJob, setActiveJob] = useState<JobStatusResponse | null>(null);
  const [results, setResults] = useState<JobResultsResponse | null>(null);
  const [overrideGrid, setOverrideGrid] = useState<RiskGrid | null>(null);
  const [landingAdviceOverride, setLandingAdviceOverride] = useState<LandingAdvice | null>(null);
  const [isStartingJob, setIsStartingJob] = useState(false);
  const [scanElapsedSec, setScanElapsedSec] = useState(0);
  const [jobError, setJobError] = useState<string | null>(null);

  // Input / Upload form state
  const [storedManifest, setStoredManifest] = useState<StoredManifestTemplate>(() =>
    loadStoredManifest(),
  );
  const [pendingFile, setPendingFile] = useState<File | null>(null);
  const [pendingManifest, setPendingManifest] = useState<File | null>(null);
  const [showGsdOverride, setShowGsdOverride] = useState(false);
  const [gsdInput, setGsdInput] = useState(() =>
    storedManifest.gsd_x_m_per_px ? String(storedManifest.gsd_x_m_per_px) : '0.50',
  );
  const [coverageInput, setCoverageInput] = useState<'valid' | 'partial' | 'missing'>(
    () => storedManifest.coverage,
  );
  const [isUploading, setIsUploading] = useState(false);
  const [uploadProgress, setUploadProgress] = useState<number | null>(null);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [localPreviewUrls, setLocalPreviewUrls] = useState<Record<string, string>>({});
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const manifestInputRef = useRef<HTMLInputElement | null>(null);

  // Map / Inspector state
  const [selectedFeature, setSelectedFeature] = useState<SelectedMapFeature>(null);
  const [hoveredDetectionId, setHoveredDetectionId] = useState<string | null>(null);
  const [selectedCandidateId, setSelectedCandidateId] = useState<string | null>(null);
  const [footprintProbe, setFootprintProbe] = useState<FootprintProbe | null>(null);
  const [isUpdatingThresholds, setIsUpdatingThresholds] = useState(false);
  const [thresholdError, setThresholdError] = useState<string | null>(null);
  const [thresholdSuccess, setThresholdSuccess] = useState(false);
  const [isRunningLandingAi, setIsRunningLandingAi] = useState(false);
  const [landingAiError, setLandingAiError] = useState<string | null>(null);
  const [fitSignal, setFitSignal] = useState(0);
  const [splitCompare, setSplitCompare] = useState(false);

  const [layers, setLayers] = useState<MapLayerState>({
    showImage: true,
    imageOpacity: 1,
    showDetections: true,
    minDetectionConfidence: 0.25,
    showRiskGrid: true,
    riskOpacity: 0.35,
    showGraticule: false,
    showLandingZones: true,
    visibleRiskClasses: {
      safe: true,
      caution: true,
      unsafe: true,
      uncertain: true,
    },
  });

  const pollTimerRef = useRef<number | null>(null);
  const pollFailureCountRef = useRef(0);

  const fetchResults = useCallback(async (jobId: string) => {
    try {
      const payload = await getJobResults(jobId);
      setResults(payload);
      setOverrideGrid(null);
      setLandingAdviceOverride(null);
      if (payload.landing_advice?.joint_winner_id) {
        setSelectedCandidateId(payload.landing_advice.joint_winner_id);
      }
    } catch (err) {
      setJobError(err instanceof ApiError ? err.message : 'Failed to load job results.');
    }
  }, []);

  const syncJobForImage = useCallback(
    (imageId: string | null, allJobs: JobStatusResponse[]) => {
      if (!imageId) {
        setActiveJob(null);
        setResults(null);
        return;
      }
      const matching = allJobs
        .filter((j) => j.image_id === imageId)
        .sort((a, b) => Date.parse(b.created_at ?? '0') - Date.parse(a.created_at ?? '0'));
      const latest = matching[0] ?? null;
      setActiveJob(latest);
      setResults(null);
      setOverrideGrid(null);
      setLandingAdviceOverride(null);
      setSelectedFeature(null);
      if (latest?.status === 'completed') {
        void fetchResults(latest.job_id);
      }
    },
    [fetchResults],
  );

  const refreshWorkspace = useCallback(async () => {
    try {
      const [loadedImages, loadedJobs, loadedGemini] = await Promise.all([
        listImages(),
        listJobs().catch(() => [] as JobStatusResponse[]),
        fetchGeminiStatus(getApiBaseUrl()).catch(() => null),
      ]);
      setApiConnected(true);
      setImages(loadedImages);
      setJobs(loadedJobs);
      setGeminiStatus(loadedGemini);
      setSelectedImageId((prev) => {
        const validPrev = prev && loadedImages.some((i) => i.image_id === prev) ? prev : null;
        const chosen = validPrev ?? loadedImages[0]?.image_id ?? null;
        syncJobForImage(chosen, loadedJobs);
        return chosen;
      });
    } catch {
      setApiConnected(false);
    }
  }, [syncJobForImage]);

  useEffect(() => {
    void refreshWorkspace();
  }, [refreshWorkspace]);

  const pollJobOnce = useCallback(
    async (jobId: string) => {
      try {
        const status = await getJobStatus(jobId);
        pollFailureCountRef.current = 0;
        setActiveJob(status);
        setJobs((prev) => [status, ...prev.filter((j) => j.job_id !== status.job_id)]);
        if (status.status === 'completed') {
          void fetchResults(jobId);
          return false;
        }
        if (status.status === 'failed') {
          setJobError(status.error ?? 'Screening job failed.');
          return false;
        }
        return true;
      } catch (err) {
        if (err instanceof ApiError && err.status === 404) {
          setActiveJob(null);
          setJobError('Scan job disappeared (backend may have restarted on Render). Click RUN SCREEN to retry.');
          return false;
        }
        pollFailureCountRef.current += 1;
        if (pollFailureCountRef.current >= 3) {
          setActiveJob(null);
          setJobError(
            err instanceof ApiError
              ? `${err.message} (polling stopped)`
              : 'Lost connection while polling scan status. Click RUN SCREEN to retry.',
          );
          return false;
        }
        return true;
      }
    },
    [fetchResults],
  );

  useEffect(() => {
    if (!activeJob || activeJob.status === 'completed' || activeJob.status === 'failed') return;
    let cancelled = false;
    let pollAttempt = 0;
    pollFailureCountRef.current = 0;
    const schedule = () => {
      const delayMs = pollAttempt < 4 ? 250 : pollAttempt < 10 ? 500 : 1000;
      pollAttempt += 1;
      pollTimerRef.current = window.setTimeout(async () => {
        if (cancelled) return;
        const more = await pollJobOnce(activeJob.job_id);
        if (!cancelled && more) schedule();
      }, delayMs);
    };
    schedule();
    return () => {
      cancelled = true;
      if (pollTimerRef.current !== null) window.clearTimeout(pollTimerRef.current);
    };
  }, [activeJob?.job_id, activeJob?.status, pollJobOnce]);

  const selectedImage = images.find((i) => i.image_id === selectedImageId) ?? null;
  const activeRegion =
    ORBITAL_SAMPLE_REGIONS.find((r) => r.id === activeRegionId) ?? ORBITAL_SAMPLE_REGIONS[0];
  const activeGrid = overrideGrid ?? results?.risk_grid ?? null;
  const activeAdvice = landingAdviceOverride ?? results?.landing_advice ?? null;
  const detections = (results?.detections ?? []) as DetectionWithGeo[];

  const filteredDetections = useMemo(
    () => detections.filter((d) => d.confidence >= layers.minDetectionConfidence),
    [detections, layers.minDetectionConfidence],
  );

  const safeTerrainPct = useMemo(() => {
    if (!activeGrid || activeGrid.cells.length === 0) return null;
    const safe = activeGrid.cells.filter((c) => c.class === 'safe').length;
    return Math.round((safe / activeGrid.cells.length) * 100);
  }, [activeGrid]);

  const classCounts = useMemo(() => {
    if (!activeGrid) return null;
    return activeGrid.cells.reduce(
      (acc, cell) => {
        acc[cell.class] = (acc[cell.class] ?? 0) + 1;
        return acc;
      },
      { safe: 0, caution: 0, unsafe: 0, uncertain: 0 } as Record<RiskClass, number>,
    );
  }, [activeGrid]);

  const orbitalPins: OrbitalPin[] = useMemo(() => {
    const presetPins: OrbitalPin[] = ORBITAL_SAMPLE_REGIONS.map((r) => ({
      id: r.id,
      label: r.product,
      subtitle: r.name,
      latDeg: r.latDeg,
      lonDeg: r.lonDeg,
      active: activeRegionId === r.id,
    }));
    if (images.length === 0) return presetPins;
    return images.map((img, idx) => {
      const preset = ORBITAL_SAMPLE_REGIONS[idx % ORBITAL_SAMPLE_REGIONS.length];
      return {
        id: img.image_id,
        label: img.source_image_id || img.image_id,
        subtitle: `${img.width_px}×${img.height_px} px`,
        latDeg: preset.latDeg + (idx > 2 ? (idx * 13) % 35 : 0),
        lonDeg: preset.lonDeg + (idx > 2 ? (idx * 27) % 60 : 0),
        active: selectedImageId === img.image_id,
      };
    });
  }, [images, selectedImageId, activeRegionId]);

  const handleSelectScene = useCallback(
    (id: string) => {
      const matchedImage = images.find((img) => img.image_id === id);
      if (matchedImage) {
        setSelectedImageId(matchedImage.image_id);
        syncJobForImage(matchedImage.image_id, jobs);
      } else {
        setActiveRegionId(id);
        if (images.length > 0) {
          const idx = ORBITAL_SAMPLE_REGIONS.findIndex((r) => r.id === id);
          const fallbackImg = images[Math.max(0, idx) % images.length];
          setSelectedImageId(fallbackImg.image_id);
          syncJobForImage(fallbackImg.image_id, jobs);
        }
      }
    },
    [images, jobs, syncJobForImage],
  );

  const cycleScene = useCallback(
    (delta: number) => {
      if (images.length > 1 && selectedImageId) {
        const cur = images.findIndex((i) => i.image_id === selectedImageId);
        const next = images[(cur + delta + images.length) % images.length];
        handleSelectScene(next.image_id);
        return;
      }
      const curR = ORBITAL_SAMPLE_REGIONS.findIndex((r) => r.id === activeRegionId);
      const nextR =
        ORBITAL_SAMPLE_REGIONS[
          (curR + delta + ORBITAL_SAMPLE_REGIONS.length) % ORBITAL_SAMPLE_REGIONS.length
        ];
      setActiveRegionId(nextR.id);
    },
    [images, selectedImageId, activeRegionId, handleSelectScene],
  );

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      if (
        target &&
        (target.tagName === 'INPUT' || target.tagName === 'SELECT' || target.tagName === 'TEXTAREA')
      ) {
        if (e.key === 'Escape') setSearchOpen(false);
        return;
      }
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        setSearchOpen((v) => !v);
      } else if (e.key.toLowerCase() === 'm') {
        setViewMode((prev) => (prev === '2d_map' ? '3d_orbit' : '2d_map'));
      } else if (e.key === '[') {
        cycleScene(-1);
      } else if (e.key === ']') {
        cycleScene(1);
      } else if (e.key === 'Escape') {
        setSearchOpen(false);
        setSelectedFeature(null);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [cycleScene]);

  async function handleRunCollectiveScan() {
    if (!selectedImage) {
      setHudTab('input');
      return;
    }
    setIsStartingJob(true);
    setJobError(null);
    setResults(null);
    try {
      const created = await startProcessingJob({
        image_id: selectedImage.image_id,
        threshold_profile: selectedProfile,
        size_method: 'max_bbox_extent',
        include_landing_advice: true,
        detection_options: {
          confidence_threshold: 0.25,
          merge_strategy: 'wbf',
          slicing_backend: 'builtin',
        },
      });
      const initial: JobStatusResponse = {
        job_id: created.job_id,
        image_id: created.image_id,
        status: created.status,
        stage: 'queued',
        threshold_profile: selectedProfile,
      };
      setActiveJob(initial);
      setJobs((prev) => [initial, ...prev.filter((j) => j.job_id !== initial.job_id)]);
    } catch (err) {
      setJobError(err instanceof ApiError ? err.message : 'Failed to submit screening job.');
    } finally {
      setIsStartingJob(false);
    }
  }

  function handleCancelScan() {
    const cancelledJobId = activeJob?.job_id;
    if (pollTimerRef.current !== null) {
      window.clearTimeout(pollTimerRef.current);
      pollTimerRef.current = null;
    }
    setIsStartingJob(false);
    setActiveJob(null);
    setJobError('Scan cancelled by user.');
    if (cancelledJobId) {
      void cancelJob(cancelledJobId).catch(() => {});
    }
  }

  function persistManifestTemplate(next: StoredManifestTemplate) {
    setStoredManifest(next);
    try {
      window.localStorage.setItem(MANIFEST_STORAGE_KEY, JSON.stringify(next));
    } catch {
      // Ignore storage quota issues cleanly.
    }
  }

  async function handleSelectManifestFile(file: File | null) {
    setPendingManifest(file);
    if (!file) return;
    try {
      const text = await file.text();
      const parsed = JSON.parse(text) as Record<string, unknown>;
      const gx =
        typeof parsed.gsd_x_m_per_px === 'number' && parsed.gsd_x_m_per_px > 0
          ? parsed.gsd_x_m_per_px
          : storedManifest.gsd_x_m_per_px;
      const gy =
        typeof parsed.gsd_y_m_per_px === 'number' && parsed.gsd_y_m_per_px > 0
          ? parsed.gsd_y_m_per_px
          : gx;
      const cov =
        parsed.coverage === 'valid' || parsed.coverage === 'partial' || parsed.coverage === 'missing'
          ? parsed.coverage
          : storedManifest.coverage;
      const frame =
        parsed.coordinate_frame === 'lunar_local_m' ? 'lunar_local_m' : 'image_px';
      const next: StoredManifestTemplate = {
        gsd_x_m_per_px: gx,
        gsd_y_m_per_px: gy,
        coverage: cov,
        coordinate_frame: frame,
        image_to_lunar: (parsed.image_to_lunar as ImageMetadata['image_to_lunar']) ?? null,
        sourceName: file.name,
      };
      persistManifestTemplate(next);
      if (gx) setGsdInput(String(gx));
      setCoverageInput(cov);
      setUploadError(null);
    } catch {
      setUploadError(`Selected file ${file.name} is not valid JSON.`);
    }
  }

  async function handleUploadRaster() {
    if (!pendingFile) return;
    setIsUploading(true);
    setUploadProgress(0);
    setUploadError(null);
    try {
      const parsedGsd = Number(gsdInput);
      const effectiveGsd =
        Number.isFinite(parsedGsd) && parsedGsd > 0 ? parsedGsd : storedManifest.gsd_x_m_per_px;
      const sourceStem = pendingFile.name.replace(/\.[^.]+$/, '') || 'nac_scene';

      // Auto-attach a sidecar manifest from stored settings when none was manually picked.
      let manifestToSend = pendingManifest;
      if (!manifestToSend) {
        const autoManifest = {
          source_image_id: sourceStem,
          gsd_x_m_per_px: effectiveGsd,
          gsd_y_m_per_px: effectiveGsd,
          coverage: coverageInput,
          coordinate_frame: storedManifest.coordinate_frame,
          image_to_lunar: storedManifest.image_to_lunar,
        };
        manifestToSend = new File(
          [JSON.stringify(autoManifest)],
          `${pendingFile.name}.json`,
          { type: 'application/json' },
        );
      }

      const resp = await uploadImage({
        file: pendingFile,
        manifest: manifestToSend,
        gsdXMPerPx: effectiveGsd ? String(effectiveGsd) : undefined,
        gsdYMPerPx: effectiveGsd ? String(effectiveGsd) : undefined,
        coverage: coverageInput,
        overwrite: true,
        onProgress: ({ percent }) => setUploadProgress(percent),
      });
      if (!/\.tiff?$/i.test(pendingFile.name)) {
        const blobUrl = URL.createObjectURL(pendingFile);
        setLocalPreviewUrls((prev) => {
          const oldUrl = prev[resp.image_id];
          if (oldUrl) URL.revokeObjectURL(oldUrl);
          return { ...prev, [resp.image_id]: blobUrl };
        });
      }
      setImages((prev) => [
        resp.metadata,
        ...prev.filter((i) => i.image_id !== resp.metadata.image_id),
      ]);
      setSelectedImageId(resp.image_id);
      setActiveJob(null);
      setResults(null);
      setPendingFile(null);
      setPendingManifest(null);
    } catch (err) {
      setUploadError(err instanceof ApiError ? err.message : 'Upload failed.');
    } finally {
      setIsUploading(false);
      setUploadProgress(null);
    }
  }

  async function handleApplyThresholds(payload: ThresholdRecalcPayload) {
    const jobId = results?.job_id ?? activeJob?.job_id;
    if (!jobId) return;
    setIsUpdatingThresholds(true);
    setThresholdError(null);
    setThresholdSuccess(false);
    try {
      const updated = await updateJobThresholds(jobId, payload, getApiBaseUrl());
      setOverrideGrid(updated.risk_grid);
      setLandingAdviceOverride(null);
      setThresholdSuccess(true);
    } catch (err) {
      setThresholdError(err instanceof Error ? err.message : 'Failed to recalculate thresholds.');
    } finally {
      setIsUpdatingThresholds(false);
    }
  }

  async function handleRunLandingConsensus(payload: LandingAdvisoryPayload) {
    const jobId = results?.job_id ?? activeJob?.job_id;
    if (!jobId) return;
    setIsRunningLandingAi(true);
    setLandingAiError(null);
    try {
      const advice = await requestLandingAdvice(jobId, payload, getApiBaseUrl());
      setLandingAdviceOverride(advice);
      setLayers((prev) => ({ ...prev, showLandingZones: true }));
      const winner = advice.candidates.find((c) => c.candidate_id === advice.joint_winner_id);
      if (winner) {
        setSelectedCandidateId(winner.candidate_id);
        setViewMode('2d_map');
        setFootprintProbe({
          centerPx: winner.center_px,
          diameter: advice.pad_diameter,
          unit: advice.unit,
        });
      }
    } catch (err) {
      setLandingAiError(err instanceof Error ? err.message : 'Gemini landing analysis failed.');
    } finally {
      setIsRunningLandingAi(false);
    }
  }

  function handleSelectCandidate(cand: LandingCandidate) {
    setSelectedCandidateId(cand.candidate_id);
    setViewMode('2d_map');
    if (activeAdvice) {
      setFootprintProbe({
        centerPx: cand.center_px,
        diameter: activeAdvice.pad_diameter,
        unit: activeAdvice.unit,
      });
    }
  }

  function handleExportGeoJson() {
    if (!results && !selectedImage) return;
    const slug = (selectedImage?.source_image_id ?? selectedImage?.image_id ?? 'scene').replace(
      /[^a-zA-Z0-9_-]/g,
      '_',
    );
    downloadJson(`moonsafe_${slug}_screening.geojson`, {
      type: 'FeatureCollection',
      screening_only: true,
      image_metadata: selectedImage,
      risk_grid: activeGrid,
      landing_advice: activeAdvice,
      features: filteredDetections.map((d) => ({
        type: 'Feature',
        id: d.detection_id,
        properties: {
          confidence: d.confidence,
          estimated_size_m: d.estimated_size_m,
          frame: d.position.frame,
          bbox_px: d.bbox_px,
        },
        geometry: {
          type: 'Point',
          coordinates: [d.position.x, d.position.y],
        },
      })),
    });
  }

  const gsdDisplay =
    selectedImage?.gsd_x_m_per_px && selectedImage.gsd_x_m_per_px > 0
      ? selectedImage.gsd_x_m_per_px.toFixed(2)
      : '0.50';
  const sceneTitle = selectedImage?.source_image_id || activeRegion.name;
  const sceneProduct = selectedImage?.image_id || activeRegion.product;
  const previewUrl = selectedImage
    ? localPreviewUrls[selectedImage.image_id] ?? getImagePreviewUrl(selectedImage.image_id)
    : undefined;
  const jobIsRunning =
    isStartingJob || activeJob?.status === 'queued' || activeJob?.status === 'running';

  useEffect(() => {
    if (!jobIsRunning) {
      setScanElapsedSec(0);
      return;
    }
    const id = window.setInterval(() => {
      setScanElapsedSec((sec) => sec + 1);
    }, 1000);
    return () => window.clearInterval(id);
  }, [jobIsRunning]);

  if (showCover) {
    return (
      <>
        <CoverHeroPage
          apiConnected={apiConnected}
          geminiConfigured={geminiStatus?.configured ?? false}
          sceneCount={images.length}
          onOpenOrbit={() => {
            setShowCover(false);
            setViewMode('3d_orbit');
            setRailVisible(true);
            setHudTab('overview');
          }}
          onOpenSurface={() => {
            setShowCover(false);
            if (!selectedImageId && images.length > 0) setSelectedImageId(images[0].image_id);
            setViewMode('3d_surface');
            setRailVisible(true);
            setHudTab('overview');
          }}
          onOpenMap={() => {
            setShowCover(false);
            if (!selectedImageId && images.length > 0) setSelectedImageId(images[0].image_id);
            setViewMode('2d_map');
            setFitSignal((n) => n + 1);
            setRailVisible(true);
            setHudTab(images.length === 0 ? 'input' : 'overview');
          }}
          onOpenInput={() => {
            setShowCover(false);
            setViewMode('3d_orbit');
            setRailVisible(true);
            setHudTab('input');
          }}
          onOpenThresholds={() => {
            setShowCover(false);
            if (!selectedImageId && images.length > 0) setSelectedImageId(images[0].image_id);
            setViewMode('2d_map');
            setFitSignal((n) => n + 1);
            setRailVisible(true);
            setHudTab('thresholds');
          }}
          onOpenGemini={() => {
            setShowCover(false);
            if (!selectedImageId && images.length > 0) setSelectedImageId(images[0].image_id);
            setViewMode('2d_map');
            setFitSignal((n) => n + 1);
            setRailVisible(true);
            setHudTab('inspector');
            setInspectorSubTab('landing');
          }}
          onOpenApiModal={() => setApiModalOpen(true)}
        />
        <ApiConfigModal
          isOpen={apiModalOpen}
          onClose={() => setApiModalOpen(false)}
          onConnected={() => void refreshWorkspace()}
        />
      </>
    );
  }

  return (
    <div className="h-screen w-screen overflow-hidden flex flex-col bg-[#03060c] text-[#e8eef7] select-none">
      {/* Top Orbital HUD Bar */}
      <header className="h-12 shrink-0 px-3.5 border-b border-slate-800/80 bg-[#050912]/95 flex items-center justify-between gap-3 z-40">
        <div className="flex items-center gap-2 min-w-0">
          <button
            type="button"
            onClick={() => setShowCover(true)}
            className="inline-flex items-center gap-1 text-xs font-medium text-slate-200 hover:text-white px-2 py-1 rounded hover:bg-slate-800/70 cursor-pointer"
          >
            <span>Cover</span>
            <ChevronDown className="w-3 h-3 text-slate-400" />
          </button>

          <button
            type="button"
            onClick={() => {
              setRailVisible(true);
              setHudTab('overview');
            }}
            className="text-xs font-medium text-slate-400 hover:text-white px-2 py-1 rounded hover:bg-slate-800/70 cursor-pointer"
          >
            Overview
          </button>

          <button
            type="button"
            onClick={() => setSearchOpen(true)}
            className="inline-flex items-center gap-2 px-2.5 py-1 rounded bg-[#0a1220] border border-slate-700/70 text-xs text-slate-400 hover:border-sky-400/50 hover:text-slate-200 cursor-pointer"
          >
            <Search className="w-3 h-3" />
            <span className="hidden sm:inline">Search</span>
            <kbd className="font-mono text-[10px] px-1 py-0.5 rounded bg-slate-800 text-slate-300">
              Ctrl+K
            </kbd>
          </button>

          <div className="hidden md:flex items-center gap-2 pl-2 font-mono text-[11px] text-slate-400 tabular-nums">
            <span>{gsdDisplay} M/PX</span>
            <span className="text-slate-700">|</span>
            <span className="text-sky-300">{filteredDetections.length} ROCKS</span>
          </div>
        </div>

        {/* Center Brand */}
        <div className="flex items-center gap-2 font-mono text-xs tracking-[0.14em] text-slate-100 font-semibold">
          <span className="w-5 h-5 rounded-full border border-sky-400/60 bg-sky-500/15 flex items-center justify-center">
            <Globe className="w-3 h-3 text-sky-400" />
          </span>
          <span>
            MOONSAFE <span className="text-slate-500">//</span>{' '}
            <span className="text-slate-400">LRO NAC</span>
          </span>
        </div>

        {/* Right Controls */}
        <div className="flex items-center gap-2">
          <div className="hidden sm:inline-flex rounded bg-[#0a1220] border border-slate-800 p-0.5 text-[11px]">
            {(['lander', 'rover', 'custom'] as ThresholdProfile[]).map((prof) => (
              <button
                key={prof}
                type="button"
                onClick={() => setSelectedProfile(prof)}
                className={`px-2.5 py-1 rounded-[3px] capitalize transition-colors cursor-pointer ${
                  selectedProfile === prof
                    ? 'bg-slate-100 text-[#050912] font-semibold'
                    : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                {prof}
              </button>
            ))}
          </div>

          <button
            type="button"
            onClick={() => setApiModalOpen(true)}
            className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded bg-[#0a1220] border border-slate-700/80 text-[11px] font-mono cursor-pointer hover:border-sky-400/50"
          >
            <span className="text-slate-400">API</span>
            <span
              className={`inline-flex items-center gap-1 px-1.5 py-0.5 rounded text-[10px] font-semibold ${
                apiConnected
                  ? 'bg-emerald-500/15 text-emerald-400'
                  : 'bg-amber-500/15 text-amber-300'
              }`}
            >
              <span
                className={`w-1.5 h-1.5 rounded-full ${
                  apiConnected ? 'bg-emerald-400' : 'bg-amber-400'
                }`}
              />
              {apiConnected ? 'LIVE' : 'OFFLINE'}
            </span>
          </button>

          <button
            type="button"
            onClick={handleExportGeoJson}
            disabled={!results && !selectedImage}
            className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded bg-[#0a1220] border border-slate-700/80 text-xs text-slate-200 hover:border-sky-400/50 disabled:opacity-40 cursor-pointer"
          >
            <Download className="w-3.5 h-3.5 text-slate-400" />
            <span className="hidden lg:inline">Export GeoJSON</span>
          </button>
        </div>
      </header>

      {/* Main Full-Viewport Orbital / Map Stage */}
      <main className="relative flex-1 min-h-0 w-full overflow-hidden">
        {/* Background Canvas Layer */}
        <div className="absolute inset-0 z-0">
          {viewMode === '3d_orbit' && (
            <OrbitalMoonCanvas
              pins={orbitalPins}
              activePinId={selectedImageId ?? activeRegionId}
              onSelectPin={handleSelectScene}
            />
          )}

          {viewMode === '3d_surface' && selectedImage && (
            <Suspense
              fallback={
                <div className="w-full h-full flex items-center justify-center text-xs font-mono text-slate-400">
                  Loading 3D lunar surface mesh…
                </div>
              }
            >
              <TerrainContext3D
                imageMetadata={selectedImage}
                previewUrl={previewUrl}
                detections={filteredDetections}
                riskGrid={activeGrid}
              />
            </Suspense>
          )}

          {viewMode === '3d_surface' && !selectedImage && (
            <div className="w-full h-full flex flex-col items-center justify-center gap-3 text-xs text-slate-400">
              <Mountain className="w-8 h-8 text-sky-400/60" />
              <p>Upload or select a scene in the INPUT tab to inspect its 3D surface terrain.</p>
              <button
                type="button"
                onClick={() => {
                  setRailVisible(true);
                  setHudTab('input');
                }}
                className="ms-btn-primary text-xs"
              >
                Open INPUT Tab
              </button>
            </div>
          )}

          {viewMode === '2d_map' && selectedImage && previewUrl && (
            <div className="w-full h-full select-text">
              <LeafletMapCanvas
                imageMetadata={selectedImage}
                previewUrl={previewUrl}
                detections={filteredDetections}
                riskGrid={activeGrid}
                layers={layers}
                selected={selectedFeature}
                hoveredDetectionId={hoveredDetectionId}
                toolMode="select"
                footprintProbe={footprintProbe}
                traverseWaypointsPx={[]}
                traverseCorridorHalfWidthPx={12}
                landingCandidates={activeAdvice?.candidates ?? []}
                selectedCandidateId={selectedCandidateId}
                imageAdjustments={DEFAULT_ADJUSTMENTS}
                fitSignal={fitSignal}
                splitCompare={splitCompare}
                onSelect={(f) => {
                  setSelectedFeature(f);
                  if (f) {
                    setRailVisible(true);
                    setHudTab('inspector');
                    setInspectorSubTab('boulders');
                  }
                }}
                onPlaceProbe={() => {}}
                onAddTraverseWaypoint={() => {}}
                onSelectLandingCandidate={handleSelectCandidate}
              />
            </div>
          )}

          {viewMode === '2d_map' && !selectedImage && (
            <div className="w-full h-full flex flex-col items-center justify-center gap-3 text-xs text-slate-400">
              <MapIcon className="w-8 h-8 text-sky-400/60" />
              <p>No raster selected yet. Upload a lunar NAC image in the INPUT tab.</p>
              <button
                type="button"
                onClick={() => {
                  setRailVisible(true);
                  setHudTab('input');
                }}
                className="ms-btn-primary text-xs"
              >
                Open INPUT Tab
              </button>
            </div>
          )}
        </div>

        {/* Floating Top-Left Options: Back to Orbit, Sample Scene & 2D Overlay Controls */}
        <div className="absolute top-3 left-3 z-20 flex flex-wrap items-center gap-2 max-w-[calc(100%-380px)]">
          {viewMode !== '3d_orbit' && (
            <button
              type="button"
              onClick={() => setViewMode('3d_orbit')}
              className="ms-panel px-3 py-1.5 rounded-full font-mono text-[11px] text-slate-200 border-slate-700/80 hover:border-sky-400/60 hover:text-white inline-flex items-center gap-1.5 cursor-pointer"
            >
              <ArrowLeft className="w-3 h-3 text-slate-300" />
              <span>3D ORBIT</span>
            </button>
          )}

          <button
            type="button"
            onClick={() => cycleScene(1)}
            className="ms-panel px-3 py-1.5 rounded-full text-xs text-sky-300 border-sky-400/35 hover:border-sky-400/70 inline-flex items-center gap-1.5 cursor-pointer"
          >
            <Sparkles className="w-3.5 h-3.5 text-sky-400" />
            <span>Try a sample scene</span>
          </button>

          {viewMode === '2d_map' && (
            <div className="ms-panel px-1.5 py-1 rounded-full border-sky-400/25 inline-flex flex-wrap items-center gap-1 text-xs">
              <button
                type="button"
                onClick={() => setLayers((prev) => ({ ...prev, showImage: !prev.showImage }))}
                className={`px-2.5 py-1 rounded-full inline-flex items-center gap-1.5 border transition-colors cursor-pointer ${
                  layers.showImage
                    ? 'bg-sky-500/20 text-sky-200 border-sky-400/50'
                    : 'bg-transparent text-slate-400 border-transparent hover:text-slate-200'
                }`}
              >
                <Eye className="w-3.5 h-3.5" />
                <span>Raw Orbiter</span>
              </button>

              <button
                type="button"
                onClick={() =>
                  setLayers((prev) => ({ ...prev, showDetections: !prev.showDetections }))
                }
                className={`px-2.5 py-1 rounded-full inline-flex items-center gap-1.5 border transition-colors cursor-pointer tabular-nums ${
                  layers.showDetections
                    ? 'bg-sky-500/20 text-sky-200 border-sky-400/50'
                    : 'bg-transparent text-slate-400 border-transparent hover:text-slate-200'
                }`}
              >
                <Crosshair className="w-3.5 h-3.5" />
                <span>YOLO Detections ({filteredDetections.length})</span>
              </button>

              <button
                type="button"
                onClick={() =>
                  setLayers((prev) => ({ ...prev, showRiskGrid: !prev.showRiskGrid }))
                }
                className={`px-2.5 py-1 rounded-full inline-flex items-center gap-1.5 border transition-colors cursor-pointer tabular-nums ${
                  layers.showRiskGrid
                    ? 'bg-sky-500/20 text-sky-200 border-sky-400/50'
                    : 'bg-transparent text-slate-400 border-transparent hover:text-slate-200'
                }`}
              >
                <Grid3x3 className="w-3.5 h-3.5" />
                <span>Hazard Grid ({activeGrid?.cells.length ?? 0})</span>
              </button>

              <span className="h-4 w-px bg-slate-700/80 mx-0.5" aria-hidden="true" />

              <button
                type="button"
                onClick={() => setSplitCompare((prev) => !prev)}
                className={`px-2.5 py-1 rounded-full inline-flex items-center gap-1.5 border transition-colors cursor-pointer ${
                  splitCompare
                    ? 'bg-sky-500/20 text-sky-200 border-sky-400/50'
                    : 'bg-transparent text-slate-300 border-slate-700/70 hover:border-sky-400/40'
                }`}
              >
                <Columns2 className="w-3.5 h-3.5" />
                <span>Split-Compare</span>
              </button>
            </div>
          )}
        </div>

        {/* Floating Top-Center Telemetry & View Mode Bar (hidden in 2D map to avoid crowding layer strip) */}
        {viewMode !== '2d_map' && (
          <div className="absolute top-3 left-1/2 -translate-x-1/2 z-20 max-w-[calc(100%-24px)] hidden lg:flex items-center gap-3 ms-panel px-3 py-1.5 border-sky-400/25">
          <div className="flex items-center gap-2 pr-2 border-r border-slate-700/70">
            <span className="w-6 h-6 rounded-full border border-sky-400/50 bg-sky-500/10 flex items-center justify-center">
              <Crosshair className="w-3.5 h-3.5 text-sky-400" />
            </span>
            <div className="leading-tight">
              <div className="flex items-center gap-1.5 text-xs font-semibold text-slate-100">
                <span className="truncate max-w-[160px]">{sceneTitle}</span>
                <span className="font-mono text-[9px] px-1 py-0.5 rounded bg-slate-800 text-slate-300">
                  LRO NAC
                </span>
                <span className="font-mono text-[9px] px-1 py-0.5 rounded bg-emerald-500/20 text-emerald-300 border border-emerald-500/35">
                  LOCKED
                </span>
              </div>
              <div className="font-mono text-[10px] text-slate-400 tabular-nums">
                {selectedImage
                  ? `${selectedImage.width_px}×${selectedImage.height_px} px · ${gsdDisplay} m/px NAC`
                  : activeRegion.coordsLabel}
              </div>
            </div>
          </div>

          <div className="flex items-center gap-1">
            <button
              type="button"
              onClick={() => cycleScene(-1)}
              className="p-1 rounded border border-slate-700/80 hover:border-sky-400/50 text-slate-300 cursor-pointer"
              title="Previous scene ([)"
            >
              <ChevronLeft className="w-3.5 h-3.5" />
            </button>
            <button
              type="button"
              onClick={() => cycleScene(1)}
              className="p-1 rounded border border-slate-700/80 hover:border-sky-400/50 text-slate-300 cursor-pointer"
              title="Next scene (])"
            >
              <ChevronRight className="w-3.5 h-3.5" />
            </button>
          </div>

          <div className="inline-flex rounded bg-[#050a14] border border-slate-800 p-0.5 font-mono text-[10.5px]">
            {(
              [
                { id: '3d_orbit', label: '3D ORBIT' },
                { id: '3d_surface', label: '3D SURFACE' },
                { id: '2d_map', label: '2D HAZARD MAP' },
              ] as const
            ).map((tab) => (
              <button
                key={tab.id}
                type="button"
                onClick={() => {
                  setViewMode(tab.id);
                  if (tab.id === '2d_map') setFitSignal((n) => n + 1);
                }}
                className={`px-2.5 py-1 rounded-[3px] transition-colors cursor-pointer ${
                  viewMode === tab.id
                    ? 'bg-sky-500/20 text-sky-300 border border-sky-400/45'
                    : 'text-slate-400 hover:text-slate-200 border border-transparent'
                }`}
              >
                {tab.label}
              </button>
            ))}
          </div>
          </div>
        )}

        {/* Floating Bottom-Left Navigation Guide */}
        {navGuideOpen && (
          <div className="hidden md:flex flex-col gap-2 absolute bottom-4 left-4 z-20 w-56 ms-panel p-3 border-sky-400/25 text-[11px]">
            <div className="flex items-center justify-between text-sky-300 font-mono text-[10px] tracking-wider font-semibold">
              <span>NAVIGATION GUIDE</span>
              <button
                type="button"
                onClick={() => setNavGuideOpen(false)}
                className="text-slate-400 hover:text-white cursor-pointer"
                aria-label="Close navigation guide"
              >
                <X className="w-3 h-3" />
              </button>
            </div>
            <div className="text-[10px] font-mono text-slate-500 uppercase">Keyboard</div>
            <div className="flex justify-between text-slate-300">
              <span>Cycle scenes</span>
              <kbd className="font-mono text-[10px] px-1 rounded bg-slate-800 text-sky-300">[ | ]</kbd>
            </div>
            <div className="flex justify-between text-slate-300">
              <span>Search scenes</span>
              <kbd className="font-mono text-[10px] px-1 rounded bg-slate-800 text-sky-300">Ctrl+K</kbd>
            </div>
            <div className="flex justify-between text-slate-300">
              <span>Toggle 3D / 2D</span>
              <kbd className="font-mono text-[10px] px-1 rounded bg-slate-800 text-sky-300">M</kbd>
            </div>
            <div className="flex justify-between text-slate-300">
              <span>Close modal</span>
              <kbd className="font-mono text-[10px] px-1 rounded bg-slate-800 text-sky-300">Esc</kbd>
            </div>
            <div className="text-[10px] font-mono text-slate-500 uppercase pt-1 border-t border-slate-800">
              3D Orbit Controls
            </div>
            <div className="flex justify-between text-slate-300">
              <span>Rotate / Pan</span>
              <span className="font-mono text-[10px] text-slate-400">Left drag</span>
            </div>
            <div className="flex justify-between text-slate-300">
              <span>Zoom</span>
              <span className="font-mono text-[10px] text-slate-400">Scroll</span>
            </div>
          </div>
        )}

        {/* Floating Bottom-Center Status Pill */}
        <div className="pointer-events-none hidden xl:flex absolute bottom-4 left-1/2 -translate-x-1/2 z-20 ms-panel px-4 py-1.5 border-slate-700/70 font-mono text-[10.5px] tracking-wider text-slate-400 uppercase">
          {viewMode === '3d_orbit'
            ? '3D LRO ORBITAL CONTEXT · CLICK ANY PIN TO LOCK REGION OR PRESS [M] FOR 2D HAZARD MAP'
            : viewMode === '2d_map'
              ? `2D HAZARD MAP · ${filteredDetections.length} BOULDERS VISIBLE · FILTER CONFIDENCE IN INSPECTOR`
              : '3D SURFACE RELIEF · DRAG TO ORBIT · SCROLL TO ZOOM'}
        </div>

        {/* Toggle Show HUD Button when hidden */}
        {!railVisible && (
          <button
            type="button"
            onClick={() => setRailVisible(true)}
            className="absolute top-3 right-3 z-20 ms-panel px-3 py-1.5 font-mono text-xs text-sky-300 border-sky-400/40 cursor-pointer"
          >
            &lt; HUD
          </button>
        )}

        {/* Floating Right Glass HUD Panel */}
        {railVisible && (
          <aside className="absolute top-3 right-3 bottom-4 z-20 w-[348px] max-w-[calc(100vw-24px)] ms-panel border-sky-400/25 flex flex-col overflow-hidden">
            {/* Panel Header */}
            <div className="px-3.5 py-2.5 border-b border-slate-800/90 flex items-center justify-between gap-2">
              <div className="flex items-center gap-2.5 min-w-0">
                <div className="w-7 h-7 rounded-full bg-gradient-to-br from-slate-400 to-slate-700 border border-slate-500/40 shrink-0" />
                <div className="min-w-0">
                  <div className="text-xs font-semibold text-slate-100 truncate">{sceneTitle}</div>
                  <div className="flex items-center gap-1 mt-0.5 font-mono text-[9.5px]">
                    <span className="px-1 rounded bg-slate-800 text-slate-300">LRO NAC</span>
                    <span className="px-1 rounded bg-sky-500/20 text-sky-300 uppercase">
                      {selectedProfile}
                    </span>
                  </div>
                </div>
              </div>
              <button
                type="button"
                onClick={() => setRailVisible(false)}
                className="font-mono text-[10px] text-slate-400 hover:text-white inline-flex items-center gap-0.5 cursor-pointer"
              >
                <span>HIDE</span>
                <ChevronRight className="w-3 h-3" />
              </button>
            </div>

            {/* 4 HUD Tabs */}
            <div className="grid grid-cols-4 border-b border-slate-800/90 bg-[#050b16]/80 font-mono text-[10px]">
              {(
                [
                  { id: 'overview', label: 'OVERVIEW' },
                  { id: 'input', label: 'INPUT' },
                  { id: 'thresholds', label: 'THRESHOLDS' },
                  { id: 'inspector', label: 'INSPECTOR' },
                ] as const
              ).map((tab) => (
                <button
                  key={tab.id}
                  type="button"
                  onClick={() => setHudTab(tab.id)}
                  className={`py-2.5 border-b-2 transition-colors cursor-pointer ${
                    hudTab === tab.id
                      ? 'border-sky-400 text-sky-300 font-semibold bg-sky-500/5'
                      : 'border-transparent text-slate-400 hover:text-slate-200'
                  }`}
                >
                  {tab.label}
                </button>
              ))}
            </div>

            {/* Tab Content */}
            <div className="flex-1 overflow-y-auto p-3.5 flex flex-col gap-3 text-xs select-text">
              {/* OVERVIEW TAB */}
              {hudTab === 'overview' && (
                <>
                  <dl className="grid grid-cols-[110px_1fr] gap-y-1.5 text-[11px] font-mono tabular-nums">
                    <dt className="text-slate-500">SCENE ID</dt>
                    <dd className="text-right text-slate-200 truncate">{sceneProduct}</dd>
                    <dt className="text-slate-500">PRODUCT</dt>
                    <dd className="text-right text-slate-200 truncate">{sceneTitle}</dd>
                    <dt className="text-slate-500">DIMENSIONS</dt>
                    <dd className="text-right text-sky-300">
                      {selectedImage
                        ? `${selectedImage.width_px} × ${selectedImage.height_px} px`
                        : '800 × 600 px'}
                    </dd>
                    <dt className="text-slate-500">RESOLUTION</dt>
                    <dd className="text-right text-slate-200">{gsdDisplay} m/px</dd>
                    <dt className="text-slate-500">COVERAGE</dt>
                    <dd className="text-right text-emerald-400 uppercase">
                      {selectedImage?.coverage ?? 'VALID'}
                    </dd>
                    <dt className="text-slate-500">COORD FRAME</dt>
                    <dd className="text-right text-slate-200">
                      {selectedImage?.coordinate_frame ?? 'image_px'}
                    </dd>
                    <dt className="text-slate-500">BOULDERS</dt>
                    <dd className="text-right text-sky-300 font-semibold">
                      {results ? filteredDetections.length : 0}
                    </dd>
                    <dt className="text-slate-500">SAFE TERRAIN</dt>
                    <dd className="text-right text-emerald-400">
                      {safeTerrainPct !== null ? `${safeTerrainPct}%` : '--%'}
                    </dd>
                    {activeAdvice && (
                      <>
                        <dt className="text-slate-500">GEMINI + ML</dt>
                        <dd className="text-right text-sky-300 font-semibold">
                          {activeAdvice.joint_winner_id ?? 'N/A'} (
                          {activeAdvice.consensus_status.replace('_', ' ')})
                        </dd>
                      </>
                    )}
                  </dl>

                  <p className="text-[11px] text-slate-400 leading-relaxed border-t border-slate-800/80 pt-2.5">
                    {activeRegion.description}
                  </p>

                  {/* Lunar Sample / Loaded Regions List */}
                  <div className="flex flex-col gap-1.5">
                    <div className="font-mono text-[10px] tracking-wider text-slate-500 uppercase">
                      {images.length > 0 ? 'Loaded Scenes' : 'Lunar Sample Regions'}
                    </div>
                    {(images.length > 0 ? images.slice(0, 4) : ORBITAL_SAMPLE_REGIONS).map((item) => {
                      const isImg = 'image_id' in item;
                      const id = isImg ? item.image_id : item.id;
                      const label = isImg ? item.source_image_id : item.name;
                      const tag = isImg ? `${item.width_px}×${item.height_px}` : item.tag;
                      const active = isImg ? selectedImageId === id : activeRegionId === id;
                      return (
                        <button
                          key={id}
                          type="button"
                          onClick={() => handleSelectScene(id)}
                          className={`px-2.5 py-2 rounded border flex items-center justify-between text-left transition-colors cursor-pointer ${
                            active
                              ? 'bg-sky-500/15 border-sky-400/55 text-slate-100'
                              : 'bg-[#070f1d] border-slate-800 text-slate-300 hover:border-slate-600'
                          }`}
                        >
                          <span className="inline-flex items-center gap-1.5 text-[11px] truncate">
                            <Sparkles className="w-3 h-3 text-sky-400 shrink-0" />
                            <span className="truncate">{label}</span>
                          </span>
                          <span className="font-mono text-[9.5px] text-slate-400 shrink-0">
                            {tag}
                          </span>
                        </button>
                      );
                    })}
                  </div>

                  {/* Live Job / Collective Status */}
                  {jobError && (
                    <div className="rounded border border-rose-500/40 bg-rose-950/40 px-2.5 py-2 text-[11px] text-rose-200">
                      {jobError}
                    </div>
                  )}

                  {activeAdvice && (
                    <div className="ms-well p-2.5 border-sky-400/35 flex flex-col gap-1.5 text-[11px]">
                      <div className="flex justify-between font-mono text-[10px] text-sky-300">
                        <span>COLLECTIVE PICK: {activeAdvice.joint_winner_id}</span>
                        <span>{activeAdvice.gemini_model}</span>
                      </div>
                      <div className="text-slate-300 leading-snug">
                        {activeAdvice.scene_terrain_summary}
                      </div>
                    </div>
                  )}

                  {!activeAdvice && results?.landing_advice_error && (
                    <div className="rounded border border-amber-500/35 bg-amber-950/30 px-2.5 py-2 text-[11px] text-amber-200">
                      ML scan completed ({detections.length} boulders). Gemini note:{' '}
                      {results.landing_advice_error.message}
                    </div>
                  )}

                  {jobIsRunning && scanElapsedSec >= 15 && (
                    <div className="px-2.5 py-2 rounded-lg border border-sky-400/25 bg-sky-500/10 text-[11px] text-sky-200 leading-snug">
                      {activeJob?.status === 'queued'
                        ? `Waiting in queue (${scanElapsedSec}s — Render may be waking from sleep or finishing an earlier CPU scan).`
                        : `Running ${activeJob?.stage ?? 'scan'} (${scanElapsedSec}s) on backend CPU…`}
                    </div>
                  )}

                  {/* Primary Action Row */}
                  <div className="grid grid-cols-2 gap-2 pt-1">
                    {jobIsRunning ? (
                      <div className="flex items-center gap-1.5">
                        <div className="ms-btn-primary text-xs py-2 flex-1 opacity-85 cursor-wait">
                          <Loader2 className="w-3.5 h-3.5 animate-spin" />
                          <span>
                            {activeJob?.stage ?? 'queued'}
                            {scanElapsedSec > 0 ? ` · ${scanElapsedSec}s` : ''}
                          </span>
                        </div>
                        <button
                          type="button"
                          onClick={handleCancelScan}
                          title="Cancel scan"
                          className="ms-btn-secondary px-2.5 py-2 text-xs text-rose-300 border-rose-400/40 hover:bg-rose-500/15"
                        >
                          <X className="w-3.5 h-3.5" />
                        </button>
                      </div>
                    ) : (
                      <button
                        type="button"
                        onClick={() => void handleRunCollectiveScan()}
                        className="ms-btn-primary text-xs py-2"
                      >
                        <Play className="w-3.5 h-3.5" />
                        <span>RUN SCREEN</span>
                      </button>
                    )}
                    <button
                      type="button"
                      onClick={() => {
                        setViewMode('2d_map');
                        setFitSignal((n) => n + 1);
                      }}
                      className="ms-btn-secondary text-xs py-2 font-mono"
                    >
                      <Layers className="w-3.5 h-3.5 text-sky-400" />
                      <span>2D ANALYZE</span>
                    </button>
                  </div>

                  <button
                    type="button"
                    onClick={() => setViewMode('3d_orbit')}
                    className="ms-btn-secondary w-full text-xs py-2 font-mono text-slate-300"
                  >
                    <Globe className="w-3.5 h-3.5 text-sky-400" />
                    <span>RETURN TO LUNAR ORBIT</span>
                  </button>
                </>
              )}

              {/* INPUT TAB (matches Image 2) */}
              {hudTab === 'input' && (
                <>
                  <div className="flex items-center justify-between font-mono text-[10px] text-slate-400">
                    <span>ORBITER RASTER UPLOAD</span>
                    <button
                      type="button"
                      onClick={() => void refreshWorkspace()}
                      className="inline-flex items-center gap-1 hover:text-sky-300 cursor-pointer"
                    >
                      <RefreshCw className="w-3 h-3" />
                      <span>SYNC</span>
                    </button>
                  </div>

                  <input
                    ref={fileInputRef}
                    type="file"
                    accept=".png,.jpg,.jpeg,.tif,.tiff"
                    className="hidden"
                    onChange={(e) => setPendingFile(e.target.files?.[0] ?? null)}
                  />
                  <input
                    ref={manifestInputRef}
                    type="file"
                    accept=".json"
                    className="hidden"
                    onChange={(e) => void handleSelectManifestFile(e.target.files?.[0] ?? null)}
                  />

                  <button
                    type="button"
                    onClick={() => fileInputRef.current?.click()}
                    onDragOver={(e) => e.preventDefault()}
                    onDrop={(e) => {
                      e.preventDefault();
                      const dropped = e.dataTransfer.files?.[0];
                      if (dropped) setPendingFile(dropped);
                    }}
                    className="w-full rounded border border-dashed border-slate-700 hover:border-sky-400/60 bg-[#050b16] p-5 flex flex-col items-center gap-1.5 text-center transition-colors cursor-pointer"
                  >
                    <Upload className="w-5 h-5 text-sky-400" />
                    <span className="text-xs font-medium text-slate-200">
                      {pendingFile ? pendingFile.name : 'Drop LRO NAC PNG / JPEG / TIFF'}
                    </span>
                    <span className="text-[10.5px] text-slate-500">
                      {pendingFile
                        ? `${(pendingFile.size / 1024).toFixed(0)} KB ready to upload`
                        : 'Click to browse orbiter raster'}
                    </span>
                  </button>

                  <button
                    type="button"
                    onClick={() => setCameraOpen(true)}
                    className="w-full ms-btn-secondary text-xs py-2 justify-center"
                  >
                    <Camera className="w-3.5 h-3.5 text-sky-400" />
                    <span>Capture from Camera</span>
                  </button>

                  <div className="flex items-center justify-between text-[11px] font-mono text-slate-400">
                    <button
                      type="button"
                      onClick={() => manifestInputRef.current?.click()}
                      className="inline-flex items-center gap-1 hover:text-sky-300 cursor-pointer"
                    >
                      <FileJson className="w-3 h-3" />
                      <span>{pendingManifest ? pendingManifest.name : 'Attach JSON'}</span>
                    </button>
                    <button
                      type="button"
                      onClick={() =>
                        downloadJson('sample_manifest.json', {
                          gsd_x_m_per_px: 0.5,
                          gsd_y_m_per_px: 0.5,
                          coverage: 'valid',
                          coordinate_frame: 'image_px',
                        })
                      }
                      className="inline-flex items-center gap-1 hover:text-sky-300 cursor-pointer"
                    >
                      <Download className="w-3 h-3" />
                      <span>Sample JSON</span>
                    </button>
                    <button
                      type="button"
                      onClick={() => setShowGsdOverride((v) => !v)}
                      className="hover:text-sky-300 cursor-pointer"
                    >
                      + GSD
                    </button>
                  </div>

                  {showGsdOverride && (
                    <div className="ms-well p-2.5 grid grid-cols-2 gap-2 text-[11px]">
                      <label className="flex flex-col gap-1 text-slate-400">
                        <span>GSD (m/px)</span>
                        <input
                          type="number"
                          step="0.05"
                          value={gsdInput}
                          onChange={(e) => {
                            const val = e.target.value;
                            setGsdInput(val);
                            const num = Number(val);
                            if (Number.isFinite(num) && num > 0) {
                              persistManifestTemplate({
                                ...storedManifest,
                                gsd_x_m_per_px: num,
                                gsd_y_m_per_px: num,
                                sourceName: `Custom (${num.toFixed(2)} m/px · ${coverageInput})`,
                              });
                            }
                          }}
                          className="ms-input py-1 px-2 text-xs font-mono"
                        />
                      </label>
                      <label className="flex flex-col gap-1 text-slate-400">
                        <span>Coverage</span>
                        <select
                          value={coverageInput}
                          onChange={(e) => {
                            const cov = e.target.value as 'valid' | 'partial' | 'missing';
                            setCoverageInput(cov);
                            persistManifestTemplate({
                              ...storedManifest,
                              coverage: cov,
                              sourceName: `Custom (${gsdInput} m/px · ${cov})`,
                            });
                          }}
                          className="ms-input py-1 px-2 text-xs font-mono"
                        >
                          <option value="valid">valid</option>
                          <option value="partial">partial</option>
                          <option value="missing">missing</option>
                        </select>
                      </label>
                    </div>
                  )}

                  <div className="rounded border border-emerald-500/30 bg-emerald-950/20 px-2.5 py-1.5 text-[10.5px] font-mono text-emerald-300 flex items-center justify-between gap-2">
                    <span className="truncate">
                      Auto-manifest: {storedManifest.sourceName} ({gsdInput} m/px · {coverageInput})
                    </span>
                    <button
                      type="button"
                      onClick={() => {
                        persistManifestTemplate(DEFAULT_STORED_MANIFEST);
                        setGsdInput('0.50');
                        setCoverageInput('valid');
                        setPendingManifest(null);
                      }}
                      className="text-slate-400 hover:text-white shrink-0 cursor-pointer"
                    >
                      Reset
                    </button>
                  </div>

                  {uploadError && (
                    <div className="rounded border border-rose-500/40 bg-rose-950/40 px-2.5 py-1.5 text-[11px] text-rose-200">
                      {uploadError}
                    </div>
                  )}

                  <label className="flex flex-col gap-1 font-mono text-[10px] text-slate-400">
                    <span>LOADED SCENES ({images.length})</span>
                    <select
                      value={selectedImageId ?? ''}
                      onChange={(e) => handleSelectScene(e.target.value)}
                      className="ms-input py-1.5 px-2 text-xs font-mono"
                    >
                      {images.length === 0 && <option value="">No scenes uploaded yet</option>}
                      {images.map((img) => (
                        <option key={img.image_id} value={img.image_id}>
                          {img.source_image_id} ({img.width_px}×{img.height_px} px)
                        </option>
                      ))}
                    </select>
                  </label>

                  {isUploading && uploadProgress !== null && (
                    <div className="flex flex-col gap-1">
                      <div className="flex justify-between font-mono text-[10px] text-sky-300">
                        <span>{uploadProgress < 100 ? 'Uploading raster…' : 'Validating raster on server…'}</span>
                        <span>{uploadProgress}%</span>
                      </div>
                      <div className="h-1.5 w-full rounded bg-slate-800 overflow-hidden">
                        <div
                          className="h-full bg-sky-400 transition-all duration-150"
                          style={{ width: `${uploadProgress}%` }}
                        />
                      </div>
                    </div>
                  )}

                  <div className="grid grid-cols-2 gap-2 pt-1">
                    <button
                      type="button"
                      onClick={() => void handleUploadRaster()}
                      disabled={!pendingFile || isUploading}
                      className="ms-btn-secondary text-xs py-2"
                    >
                      <Upload className="w-3.5 h-3.5" />
                      <span>
                        {isUploading
                          ? uploadProgress !== null
                            ? `Uploading ${uploadProgress}%`
                            : 'Uploading…'
                          : 'Upload Raster'}
                      </span>
                    </button>
                    {jobIsRunning ? (
                      <div className="flex items-center gap-1.5">
                        <div className="ms-btn-primary text-xs py-2 flex-1 opacity-85 cursor-wait">
                          <Loader2 className="w-3.5 h-3.5 animate-spin" />
                          <span>
                            {activeJob?.stage ?? 'queued'}
                            {scanElapsedSec > 0 ? ` · ${scanElapsedSec}s` : ''}
                          </span>
                        </div>
                        <button
                          type="button"
                          onClick={handleCancelScan}
                          title="Cancel scan"
                          className="ms-btn-secondary px-2.5 py-2 text-xs text-rose-300 border-rose-400/40 hover:bg-rose-500/15"
                        >
                          <X className="w-3.5 h-3.5" />
                        </button>
                      </div>
                    ) : (
                      <button
                        type="button"
                        onClick={() => void handleRunCollectiveScan()}
                        disabled={!selectedImage}
                        className="ms-btn-primary text-xs py-2"
                      >
                        <Play className="w-3.5 h-3.5" />
                        <span>Run Screening</span>
                      </button>
                    )}
                  </div>
                </>
              )}

              {/* THRESHOLDS TAB */}
              {hudTab === 'thresholds' && (
                <ThresholdControlsPanel
                  disabled={!results}
                  isUpdating={isUpdatingThresholds}
                  activeProfile={activeGrid?.threshold_profile ?? selectedProfile}
                  currentThresholds={results?.thresholds}
                  updateError={thresholdError}
                  updateSuccess={thresholdSuccess}
                  confidenceCutoff={layers.minDetectionConfidence}
                  onConfidenceCutoffChange={(nextConf) =>
                    setLayers((prev) => ({ ...prev, minDetectionConfidence: nextConf }))
                  }
                  onApply={(p) => void handleApplyThresholds(p)}
                />
              )}

              {/* INSPECTOR TAB */}
              {hudTab === 'inspector' && (
                <div className="flex flex-col gap-3">
                  <div className="grid grid-cols-3 gap-1 rounded bg-[#050b16] border border-slate-800 p-0.5 font-mono text-[10px]">
                    {(
                      [
                        { id: 'landing', label: 'ML + GEMINI' },
                        { id: 'layers', label: 'LAYERS' },
                        { id: 'boulders', label: `ROCKS (${filteredDetections.length})` },
                      ] as const
                    ).map((sub) => (
                      <button
                        key={sub.id}
                        type="button"
                        onClick={() => setInspectorSubTab(sub.id)}
                        className={`py-1.5 rounded-[3px] cursor-pointer ${
                          inspectorSubTab === sub.id
                            ? 'bg-sky-500/20 text-sky-300 font-semibold'
                            : 'text-slate-400 hover:text-slate-200'
                        }`}
                      >
                        {sub.label}
                      </button>
                    ))}
                  </div>

                  {inspectorSubTab === 'landing' && (
                    <LandingAdvisorPanel
                      disabled={!results}
                      gsdKnown={selectedImage ? hasReliableGsd(selectedImage) : false}
                      defaultPadDiameter={selectedImage && hasReliableGsd(selectedImage) ? 25 : 96}
                      geminiStatus={geminiStatus}
                      advice={activeAdvice}
                      selectedCandidateId={selectedCandidateId}
                      isLoading={isRunningLandingAi}
                      error={landingAiError ?? results?.landing_advice_error?.message ?? null}
                      onRunConsensus={(p) => void handleRunLandingConsensus(p)}
                      onSelectCandidate={handleSelectCandidate}
                    />
                  )}

                  {inspectorSubTab === 'layers' && (
                    <LayerControls
                      layers={layers}
                      detectionCount={detections.length}
                      cellCount={activeGrid?.cells.length ?? 0}
                      landingCandidateCount={activeAdvice?.candidates.length ?? 0}
                      classCounts={classCounts}
                      onChange={setLayers}
                    />
                  )}

                  {inspectorSubTab === 'boulders' && (
                    <>
                      <InspectionPanel
                        selected={selectedFeature}
                        onClear={() => setSelectedFeature(null)}
                      />
                      <div className="flex flex-col gap-1.5 max-h-72 overflow-y-auto">
                        {filteredDetections.slice(0, 120).map((det) => (
                          <button
                            key={det.detection_id}
                            type="button"
                            onMouseEnter={() => setHoveredDetectionId(det.detection_id)}
                            onMouseLeave={() => setHoveredDetectionId(null)}
                            onClick={() => {
                              setSelectedFeature({ kind: 'detection', detection: det });
                              setViewMode('2d_map');
                            }}
                            className="text-left px-2.5 py-2 rounded border border-slate-800 bg-[#050b16] hover:border-sky-400/50 text-[11px] font-mono cursor-pointer flex justify-between"
                          >
                            <span className="text-sky-300 truncate">{det.detection_id}</span>
                            <span className="text-slate-200">
                              {(det.confidence * 100).toFixed(0)}%
                            </span>
                          </button>
                        ))}
                      </div>
                    </>
                  )}
                </div>
              )}
            </div>
          </aside>
        )}
      </main>

      {/* Ctrl+K Search Modal */}
      {searchOpen && (
        <div
          className="fixed inset-0 z-50 bg-black/70 backdrop-blur-sm flex items-start justify-center pt-20 p-4"
          onClick={() => setSearchOpen(false)}
        >
          <div
            className="ms-panel w-full max-w-md border-sky-400/40 p-3 flex flex-col gap-2"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-center gap-2 border-b border-slate-800 pb-2">
              <Search className="w-4 h-4 text-sky-400" />
              <input
                autoFocus
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                placeholder="Search lunar scenes or product IDs…"
                className="bg-transparent text-xs text-slate-100 outline-none flex-1"
              />
              <button
                type="button"
                onClick={() => setSearchOpen(false)}
                className="text-slate-400 hover:text-white cursor-pointer"
              >
                <X className="w-4 h-4" />
              </button>
            </div>
            <div className="max-h-60 overflow-y-auto flex flex-col gap-1">
              {images
                .filter((i) =>
                  `${i.source_image_id} ${i.image_id}`
                    .toLowerCase()
                    .includes(searchQuery.toLowerCase()),
                )
                .map((img) => (
                  <button
                    key={img.image_id}
                    type="button"
                    onClick={() => {
                      handleSelectScene(img.image_id);
                      setSearchOpen(false);
                    }}
                    className="text-left px-2.5 py-2 rounded hover:bg-sky-500/15 text-xs flex justify-between cursor-pointer"
                  >
                    <span className="text-slate-100">{img.source_image_id}</span>
                    <span className="font-mono text-[10px] text-slate-400">
                      {img.width_px}×{img.height_px}
                    </span>
                  </button>
                ))}
            </div>
          </div>
        </div>
      )}

      <ApiConfigModal
        isOpen={apiModalOpen}
        onClose={() => setApiModalOpen(false)}
        onConnected={() => void refreshWorkspace()}
      />

      <CameraCaptureModal
        isOpen={cameraOpen}
        onClose={() => setCameraOpen(false)}
        onCapture={(file) => {
          setPendingFile(file);
          setUploadError(null);
        }}
      />

      <PwaInstallPrompt />
    </div>
  );
}

export default App;
