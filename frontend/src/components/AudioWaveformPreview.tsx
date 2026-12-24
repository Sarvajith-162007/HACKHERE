import React, { useEffect, useRef, useState } from 'react';
import { Play, Pause, Volume2 } from 'lucide-react';
import { formatDuration } from '../utils/fileHelpers';

interface AudioWaveformPreviewProps {
  file: File;
  previewUrl: string;
  fileName: string;
}

/**
 * Renders a real amplitude waveform extracted directly from the user's uploaded
 * audio file using the Web Audio API, paired with clean playback controls.
 */
export const AudioWaveformPreview: React.FC<AudioWaveformPreviewProps> = ({
  file,
  previewUrl,
  fileName,
}) => {
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [peaks, setPeaks] = useState<number[] | null>(null);
  const [decodeFailed, setDecodeFailed] = useState(false);
  const [isPlaying, setIsPlaying] = useState(false);
  const [currentTime, setCurrentTime] = useState(0);
  const [duration, setDuration] = useState(0);

  // Extract genuine waveform peaks from the submitted audio file
  useEffect(() => {
    let cancelled = false;
    setPeaks(null);
    setDecodeFailed(false);

    const decode = async () => {
      try {
        const AudioCtx =
          window.AudioContext ||
          (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
        if (!AudioCtx) {
          setDecodeFailed(true);
          return;
        }
        const buffer = await file.arrayBuffer();
        const ctx = new AudioCtx();
        const audioBuffer = await ctx.decodeAudioData(buffer.slice(0));
        await ctx.close();

        if (cancelled) return;

        const channelData = audioBuffer.getChannelData(0);
        const barCount = 96;
        const blockSize = Math.max(1, Math.floor(channelData.length / barCount));
        const computed: number[] = [];

        let maxPeak = 0.001;
        for (let i = 0; i < barCount; i++) {
          const start = i * blockSize;
          let sum = 0;
          let count = 0;
          const step = Math.max(1, Math.floor(blockSize / 64));
          for (let j = start; j < start + blockSize && j < channelData.length; j += step) {
            const abs = Math.abs(channelData[j]);
            sum += abs;
            count++;
          }
          const avg = count > 0 ? sum / count : 0;
          if (avg > maxPeak) maxPeak = avg;
          computed.push(avg);
        }

        setPeaks(computed.map((p) => Math.max(0.06, p / maxPeak)));
      } catch {
        if (!cancelled) setDecodeFailed(true);
      }
    };

    void decode();
    return () => {
      cancelled = true;
    };
  }, [file]);

  // Draw waveform canvas synchronized with playback progress
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !peaks) return;

    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const dpr = window.devicePixelRatio || 1;
    const width = canvas.clientWidth || 420;
    const height = canvas.clientHeight || 88;
    canvas.width = width * dpr;
    canvas.height = height * dpr;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    ctx.clearRect(0, 0, width, height);

    const progress = duration > 0 ? currentTime / duration : 0;
    const barGap = 2;
    const barWidth = Math.max(2, (width - barGap * (peaks.length - 1)) / peaks.length);
    const midY = height / 2;

    peaks.forEach((amp, i) => {
      const barRatio = i / peaks.length;
      const barHeight = Math.max(4, amp * (height - 14));
      const x = i * (barWidth + barGap);
      const y = midY - barHeight / 2;

      ctx.fillStyle = barRatio <= progress ? '#1B3B2A' : '#B9CAB6';
      ctx.beginPath();
      ctx.roundRect(x, y, barWidth, barHeight, 2);
      ctx.fill();
    });
  }, [peaks, currentTime, duration]);

  const togglePlay = () => {
    const audio = audioRef.current;
    if (!audio) return;
    if (audio.paused) {
      void audio.play();
    } else {
      audio.pause();
    }
  };

  const handleSeek = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const audio = audioRef.current;
    const canvas = canvasRef.current;
    if (!audio || !canvas || duration <= 0) return;
    const rect = canvas.getBoundingClientRect();
    const ratio = Math.min(1, Math.max(0, (e.clientX - rect.left) / rect.width));
    audio.currentTime = ratio * duration;
    setCurrentTime(audio.currentTime);
  };

  return (
    <div className="rounded-xl border border-[#DCE5D8] bg-[#F6F8F3] p-4">
      <audio
        ref={audioRef}
        src={previewUrl}
        preload="metadata"
        onLoadedMetadata={(e) => setDuration(e.currentTarget.duration || 0)}
        onTimeUpdate={(e) => setCurrentTime(e.currentTarget.currentTime)}
        onPlay={() => setIsPlaying(true)}
        onPause={() => setIsPlaying(false)}
        onEnded={() => setIsPlaying(false)}
      />

      <div className="flex items-center justify-between gap-3">
        <div className="flex items-center gap-2.5 min-w-0">
          <button
            type="button"
            onClick={togglePlay}
            aria-label={isPlaying ? `Pause ${fileName}` : `Play ${fileName}`}
            className="flex h-9 w-9 shrink-0 items-center justify-center rounded-full bg-[#1B3B2A] text-white transition-colors hover:bg-[#10271D]"
          >
            {isPlaying ? <Pause className="h-4 w-4" /> : <Play className="ml-0.5 h-4 w-4" />}
          </button>
          <div className="min-w-0">
            <p className="truncate text-xs font-medium text-[#0E1F18]">{fileName}</p>
            <p className="text-[11px] text-[#4A5F55]">
              {formatDuration(currentTime)} / {formatDuration(duration)}
            </p>
          </div>
        </div>
        <Volume2 className="h-4 w-4 shrink-0 text-[#4A5F55]" aria-hidden="true" />
      </div>

      {peaks ? (
        <div className="mt-3">
          <canvas
            ref={canvasRef}
            onClick={handleSeek}
            className="h-[80px] w-full cursor-pointer"
            aria-label={`Waveform for ${fileName}. Click to seek.`}
          />
          <p className="mt-1 text-[10px] text-[#4A5F55]">
            Waveform derived directly from your uploaded audio file. Click along the bar to seek.
          </p>
        </div>
      ) : decodeFailed ? (
        <audio
          controls
          src={previewUrl}
          className="mt-3 h-9 w-full"
          aria-label={`Audio playback for ${fileName}`}
        />
      ) : (
        <div className="mt-3 flex h-[80px] items-center justify-center rounded-lg border border-dashed border-[#DCE5D8] text-xs text-[#4A5F55]">
          Extracting waveform from recording…
        </div>
      )}
    </div>
  );
};
