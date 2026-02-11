
import React, { useState, useRef, useCallback } from 'react';
import { createRoot } from 'react-dom/client';
import { GoogleGenAI, LiveServerMessage, Modality, Type, FunctionDeclaration } from '@google/genai';
import { 
  Briefcase, 
  Mic, 
  Phone, 
  PhoneOff, 
  User, 
  CheckCircle2, 
  XCircle, 
  Loader2, 
  MessageSquare,
  BarChart3,
  Calendar,
  Plus,
  AlertCircle,
  ThumbsUp,
  ThumbsDown,
  Mail,
  Send,
  Sparkles,
  WifiOff
} from 'lucide-react';

// --- Types & Constants ---
const SAMPLE_RATE = 16000;
const OUTPUT_SAMPLE_RATE = 24000;

interface JobRole {
  id: string;
  title: string;
  department: string;
  description: string;
}

const JOBS: JobRole[] = [
  { id: 'swe-intern', title: 'Software Engineering Intern', department: 'Engineering', description: 'Focus: React, TypeScript, and passion for distributed systems.' },
  { id: 'pd-entry', title: 'Junior Product Designer', department: 'Design', description: 'Focus: Accessibility, modern UI patterns, and Figma mastery.' },
  { id: 'mkt-associate', title: 'Marketing Associate', department: 'Growth', description: 'Focus: Brand scaling and performance marketing analytics.' }
];

// --- Audio Utilities ---
function encode(bytes: Uint8Array) {
  let binary = '';
  const len = bytes.byteLength;
  for (let i = 0; i < len; i++) {
    binary += String.fromCharCode(bytes[i]);
  }
  return btoa(binary);
}

function decode(base64: string) {
  const binaryString = atob(base64);
  const len = binaryString.length;
  const bytes = new Uint8Array(len);
  for (let i = 0; i < len; i++) {
    bytes[i] = binaryString.charCodeAt(i);
  }
  return bytes;
}

async function decodeAudioData(
  data: Uint8Array,
  ctx: AudioContext,
  sampleRate: number,
  numChannels: number,
): Promise<AudioBuffer> {
  const dataInt16 = new Int16Array(data.buffer);
  const frameCount = dataInt16.length / numChannels;
  const buffer = ctx.createBuffer(numChannels, frameCount, sampleRate);

  for (let channel = 0; channel < numChannels; channel++) {
    const channelData = buffer.getChannelData(channel);
    for (let i = 0; i < frameCount; i++) {
      channelData[i] = dataInt16[i * numChannels + channel] / 32768.0;
    }
  }
  return buffer;
}

// --- Components ---

const TalentStreamAI = () => {
  const [selectedJob, setSelectedJob] = useState<JobRole | null>(null);
  const [customJob, setCustomJob] = useState('');
  const [isConnecting, setIsConnecting] = useState(false);
  const [isValidating, setIsValidating] = useState(false);
  const [isConnected, setIsConnected] = useState(false);
  const [connectionError, setConnectionError] = useState<string | null>(null);
  const [transcriptions, setTranscriptions] = useState<{ role: 'user' | 'ai'; text: string }[]>([]);
  const [evaluation, setEvaluation] = useState<{ 
    score: number; 
    summary: string; 
    verdict: 'hired' | 'rejected' | null;
    pros: string[];
    cons: string[];
  }>({
    score: 0,
    summary: '',
    verdict: null,
    pros: [],
    cons: []
  });
  const [isInterviewBooked, setIsInterviewBooked] = useState(false);
  const [email, setEmail] = useState('');
  const [isEmailSent, setIsEmailSent] = useState(false);
  const [isSendingEmail, setIsSendingEmail] = useState(false);

  // Refs for Audio and Live Session
  const sessionRef = useRef<any>(null);
  const inputAudioCtxRef = useRef<AudioContext | null>(null);
  const outputAudioCtxRef = useRef<AudioContext | null>(null);
  const nextStartTimeRef = useRef<number>(0);
  const audioSourcesRef = useRef<Set<AudioBufferSourceNode>>(new Set());
  const streamRef = useRef<MediaStream | null>(null);
  const visualizerCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const animationFrameRef = useRef<number | null>(null);
  const analyserRef = useRef<AnalyserNode | null>(null);
  const isEndingRef = useRef(false);
  
  // Clean up nodes explicitly
  const micSourceRef = useRef<MediaStreamAudioSourceNode | null>(null);
  const scriptProcessorRef = useRef<ScriptProcessorNode | null>(null);

  // Current transcription buffers
  const currentInputTranscription = useRef('');
  const currentOutputTranscription = useRef('');

  const bookInterviewFunction: FunctionDeclaration = {
    name: 'book_human_interview',
    parameters: {
      type: Type.OBJECT,
      description: 'Call this ONLY if the candidate is exceptionally strong.',
      properties: {
        candidate_name: { type: Type.STRING },
        justification: { type: Type.STRING },
        fit_score: { type: Type.NUMBER }
      },
      required: ['candidate_name', 'justification', 'fit_score'],
    },
  };

  const submitEvaluationFunction: FunctionDeclaration = {
    name: 'submit_final_evaluation',
    parameters: {
      type: Type.OBJECT,
      description: 'Call this to wrap up the interview and provide detailed feedback.',
      properties: {
        summary: { type: Type.STRING, description: 'High level summary of the interview' },
        verdict: { type: Type.STRING, enum: ['hired', 'rejected'] },
        technical_score: { type: Type.NUMBER, description: 'Score out of 10' },
        pros: { 
          type: Type.ARRAY, 
          items: { type: Type.STRING },
          description: 'A list of 3-4 strengths the candidate showed' 
        },
        cons: { 
          type: Type.ARRAY, 
          items: { type: Type.STRING },
          description: 'A list of 3-4 areas for improvement' 
        }
      },
      required: ['summary', 'verdict', 'technical_score', 'pros', 'cons'],
    },
  };

  const endCall = useCallback(() => {
    isEndingRef.current = true;
    
    // Stop recording first
    if (scriptProcessorRef.current) {
      scriptProcessorRef.current.onaudioprocess = null;
      scriptProcessorRef.current.disconnect();
      scriptProcessorRef.current = null;
    }
    if (micSourceRef.current) {
      micSourceRef.current.disconnect();
      micSourceRef.current = null;
    }

    if (sessionRef.current) {
      try {
        sessionRef.current.close();
      } catch (e) {
        console.warn('Error closing session:', e);
      }
      sessionRef.current = null;
    }
    if (streamRef.current) {
      streamRef.current.getTracks().forEach(track => track.stop());
      streamRef.current = null;
    }
    if (inputAudioCtxRef.current) {
      if (inputAudioCtxRef.current.state !== 'closed') {
        inputAudioCtxRef.current.close().catch(() => {});
      }
      inputAudioCtxRef.current = null;
    }
    if (outputAudioCtxRef.current) {
      if (outputAudioCtxRef.current.state !== 'closed') {
        outputAudioCtxRef.current.close().catch(() => {});
      }
      outputAudioCtxRef.current = null;
    }
    if (animationFrameRef.current) {
      cancelAnimationFrame(animationFrameRef.current);
      animationFrameRef.current = null;
    }
    
    setIsConnected(false);
    setIsConnecting(false);
    setIsValidating(false);
  }, []);

  const validateRole = async (role: string) => {
    try {
      const ai = new GoogleGenAI({ apiKey: process.env.API_KEY });
      const response = await ai.models.generateContent({
        model: 'gemini-3-flash-preview',
        contents: `Is "${role}" a plausible job role or internship title? If it is complete gibberish or nonsensical, answer "NO". If it is a real role, answer "YES". 
        
        ONLY answer with "YES" or "NO".`,
      });
      const result = response.text?.trim().toUpperCase();
      return result === 'YES';
    } catch (e) {
      console.error('Validation failed', e);
      return true;
    }
  };

  const handleSendEmail = () => {
    if (!email.includes('@')) {
      alert("Please enter a valid email address.");
      return;
    }
    setIsSendingEmail(true);
    setTimeout(() => {
      setIsSendingEmail(false);
      setIsEmailSent(true);
    }, 1500);
  };

  const startCall = async () => {
    const activeRole = customJob.trim() || selectedJob?.title;
    if (!activeRole) return;
    
    endCall();
    isEndingRef.current = false;
    setConnectionError(null);

    if (customJob.trim()) {
      setIsValidating(true);
      const isValid = await validateRole(customJob.trim());
      setIsValidating(false);
      
      if (!isValid) {
        window.alert(`Sorry, "${customJob}" doesn't seem to be a real job role. Please check for typos and try again!`);
        return;
      }
    }

    setIsConnecting(true);
    setTranscriptions([]);
    setEvaluation({ score: 0, summary: '', verdict: null, pros: [], cons: [] });
    setIsInterviewBooked(false);
    setIsEmailSent(false);
    setEmail('');

    try {
      const ai = new GoogleGenAI({ apiKey: process.env.API_KEY });
      
      inputAudioCtxRef.current = new (window.AudioContext || (window as any).webkitAudioContext)({ sampleRate: SAMPLE_RATE });
      outputAudioCtxRef.current = new (window.AudioContext || (window as any).webkitAudioContext)({ sampleRate: OUTPUT_SAMPLE_RATE });
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      streamRef.current = stream;

      analyserRef.current = inputAudioCtxRef.current.createAnalyser();
      micSourceRef.current = inputAudioCtxRef.current.createMediaStreamSource(stream);
      micSourceRef.current.connect(analyserRef.current);
      drawVisualizer();

      const sessionPromise = ai.live.connect({
        model: 'gemini-2.5-flash-native-audio-preview-12-2025',
        config: {
          responseModalities: [Modality.AUDIO],
          speechConfig: {
            voiceConfig: { prebuiltVoiceConfig: { voiceName: 'Charon' } },
          },
          thinkingConfig: { thinkingBudget: 0 },
          systemInstruction: `You are Alex, a Technical Recruiter for the role: ${activeRole}. 
          Assess skills quickly and be very concise. 
          Use 'book_human_interview' for high performers. 
          Use 'submit_final_evaluation' to wrap up with detailed feedback (pros/cons).`,
          tools: [{ functionDeclarations: [bookInterviewFunction, submitEvaluationFunction] }],
          inputAudioTranscription: {},
          outputAudioTranscription: {},
        },
        callbacks: {
          onopen: () => {
            if (isEndingRef.current) return;
            setIsConnected(true);
            setIsConnecting(false);
            
            if (inputAudioCtxRef.current?.state === 'suspended') {
              inputAudioCtxRef.current.resume();
            }

            const scriptProcessor = inputAudioCtxRef.current!.createScriptProcessor(4096, 1, 1);
            scriptProcessorRef.current = scriptProcessor;

            scriptProcessor.onaudioprocess = (e) => {
              if (isEndingRef.current || !sessionRef.current) return;
              
              const inputData = e.inputBuffer.getChannelData(0);
              const int16 = new Int16Array(inputData.length);
              for (let i = 0; i < inputData.length; i++) {
                int16[i] = inputData[i] * 32768;
              }
              const pcmBlob = {
                data: encode(new Uint8Array(int16.buffer)),
                mimeType: 'audio/pcm;rate=16000',
              };
              
              sessionPromise.then(session => {
                if (session && sessionRef.current && !isEndingRef.current) {
                  try {
                    session.sendRealtimeInput({ media: pcmBlob });
                  } catch (err) {
                    console.error('Failed to send audio:', err);
                  }
                }
              });
            };
            micSourceRef.current!.connect(scriptProcessor);
            scriptProcessor.connect(inputAudioCtxRef.current!.destination);
          },
          onmessage: async (message: LiveServerMessage) => {
            if (isEndingRef.current) return;

            if (message.serverContent?.inputTranscription) {
              currentInputTranscription.current += (message.serverContent.inputTranscription.text || '');
            }
            if (message.serverContent?.outputTranscription) {
              currentOutputTranscription.current += (message.serverContent.outputTranscription.text || '');
            }
            if (message.serverContent?.turnComplete) {
              if (currentInputTranscription.current.trim()) {
                setTranscriptions(prev => [...prev, { role: 'user', text: String(currentInputTranscription.current) }]);
                currentInputTranscription.current = '';
              }
              if (currentOutputTranscription.current.trim()) {
                setTranscriptions(prev => [...prev, { role: 'ai', text: String(currentOutputTranscription.current) }]);
                currentOutputTranscription.current = '';
              }
            }

            const base64Audio = message.serverContent?.modelTurn?.parts?.[0]?.inlineData?.data;
            if (base64Audio && outputAudioCtxRef.current) {
              nextStartTimeRef.current = Math.max(nextStartTimeRef.current, outputAudioCtxRef.current.currentTime);
              const audioBuffer = await decodeAudioData(decode(base64Audio), outputAudioCtxRef.current, OUTPUT_SAMPLE_RATE, 1);
              const source = outputAudioCtxRef.current.createBufferSource();
              source.buffer = audioBuffer;
              source.connect(outputAudioCtxRef.current.destination);
              source.addEventListener('ended', () => audioSourcesRef.current.delete(source));
              source.start(nextStartTimeRef.current);
              nextStartTimeRef.current += audioBuffer.duration;
              audioSourcesRef.current.add(source);
            }

            if (message.toolCall) {
              for (const fc of message.toolCall.functionCalls) {
                if (fc.name === 'book_human_interview') {
                  setIsInterviewBooked(true);
                  sessionPromise.then(s => {
                    if (s && sessionRef.current) s.sendToolResponse({
                      functionResponses: [{
                        id: fc.id, 
                        name: fc.name, 
                        response: { result: 'Candidate flagged for human interview' } 
                      }]
                    });
                  });
                } else if (fc.name === 'submit_final_evaluation') {
                  const args = fc.args as any;
                  setEvaluation({
                    score: Number(args.technical_score || 0),
                    summary: String(args.summary || ''),
                    verdict: args.verdict as any,
                    pros: Array.isArray(args.pros) ? args.pros : [],
                    cons: Array.isArray(args.cons) ? args.cons : []
                  });
                  sessionPromise.then(s => {
                    if (s && sessionRef.current) s.sendToolResponse({
                      functionResponses: [{
                        id: fc.id, 
                        name: fc.name, 
                        response: { result: 'Evaluation saved' } 
                      }]
                    });
                  });
                  setTimeout(() => endCall(), 4000);
                }
              }
            }

            if (message.serverContent?.interrupted) {
              audioSourcesRef.current.forEach(s => { try { s.stop(); } catch(e){} });
              audioSourcesRef.current.clear();
              nextStartTimeRef.current = 0;
            }
          },
          onclose: () => {
            if (!isEndingRef.current) endCall();
          },
          onerror: (e) => {
            console.error('Session error:', e);
            setConnectionError("Network connection interrupted. Please check your internet and try again.");
            endCall();
          },
        }
      });

      sessionRef.current = await sessionPromise;
    } catch (err) {
      console.error('Call initialization failed:', err);
      setConnectionError("Failed to establish network connection. Please try again.");
      setIsConnecting(false);
      endCall();
    }
  };

  const drawVisualizer = () => {
    if (!visualizerCanvasRef.current || !analyserRef.current) return;
    const canvas = visualizerCanvasRef.current;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const renderFrame = () => {
      if (!analyserRef.current) return;
      animationFrameRef.current = requestAnimationFrame(renderFrame);
      const dataArray = new Uint8Array(analyserRef.current.frequencyBinCount);
      analyserRef.current.getByteFrequencyData(dataArray);

      ctx.clearRect(0, 0, canvas.width, canvas.height);
      const centerX = canvas.width / 2;
      const centerY = canvas.height / 2;
      const radius = 60;

      ctx.beginPath();
      ctx.arc(centerX, centerY, radius, 0, 2 * Math.PI);
      ctx.strokeStyle = isConnected ? '#3b82f6' : '#475569';
      ctx.lineWidth = 2;
      ctx.stroke();

      for (let i = 0; i < 64; i++) {
        const angle = (i / 64) * Math.PI * 2;
        const barHeight = (dataArray[i * 2] || 0) / 2.5;
        const x1 = centerX + Math.cos(angle) * (radius + 5);
        const y1 = centerY + Math.sin(angle) * (radius + 5);
        const x2 = centerX + Math.cos(angle) * (radius + 5 + barHeight);
        const y2 = centerY + Math.sin(angle) * (radius + 5 + barHeight);
        ctx.beginPath();
        ctx.moveTo(x1, y1);
        ctx.lineTo(x2, y2);
        ctx.strokeStyle = '#3b82f6';
        ctx.lineWidth = 2;
        ctx.stroke();
      }
    };
    renderFrame();
  };

  const activeRoleName = customJob.trim() || selectedJob?.title;

  return (
    <div className="min-h-screen bg-[#0a0a0c] text-slate-100 p-4 md:p-8">
      <header className="max-w-6xl mx-auto flex justify-between items-center mb-12">
        <div className="flex items-center gap-3">
          <div className="w-10 h-10 bg-blue-600 rounded-xl flex items-center justify-center">
            <Briefcase className="text-white w-6 h-6" />
          </div>
          <div>
            <h1 className="text-xl font-bold">TalentStream <span className="text-blue-500">AI</span></h1>
            <p className="text-[10px] text-slate-500 font-bold uppercase tracking-widest">Low Latency Recruiter</p>
          </div>
        </div>
        {isConnected && (
          <div className="flex items-center gap-2 bg-slate-900 px-3 py-1.5 rounded-full border border-slate-800 animate-pulse">
            <div className="w-2 h-2 bg-green-500 rounded-full" />
            <span className="text-[10px] font-bold text-slate-400 uppercase tracking-tighter">Live Session</span>
          </div>
        )}
      </header>

      <main className="max-w-6xl mx-auto grid grid-cols-1 lg:grid-cols-12 gap-8">
        <div className="lg:col-span-4 space-y-6">
          {!isConnected && !evaluation.verdict ? (
            <div className="space-y-6">
              <div className="space-y-2">
                <h2 className="text-sm font-bold text-slate-500 uppercase tracking-widest px-1">Target Position</h2>
                <div className="relative group">
                  <div className="absolute inset-y-0 left-0 flex items-center pl-4 pointer-events-none">
                    <Plus className="w-4 h-4 text-blue-500" />
                  </div>
                  <input 
                    type="text" 
                    placeholder="Type any role..."
                    value={customJob}
                    onChange={(e) => {
                      setCustomJob(e.target.value);
                      if(e.target.value.trim()) setSelectedJob(null);
                    }}
                    className="w-full bg-slate-900/40 border border-slate-800 rounded-2xl py-4 pl-12 pr-4 text-sm font-medium focus:ring-2 focus:ring-blue-500 outline-none transition-all group-hover:border-slate-700"
                  />
                </div>
              </div>

              <div className="space-y-3">
                <h2 className="text-sm font-bold text-slate-500 uppercase tracking-widest px-1">Curated Openings</h2>
                {JOBS.map((job) => (
                  <button
                    key={job.id}
                    onClick={() => {
                      setSelectedJob(job);
                      setCustomJob('');
                    }}
                    className={`w-full text-left p-5 rounded-2xl border transition-all ${
                      selectedJob?.id === job.id 
                        ? 'bg-blue-600/10 border-blue-500/50 shadow-lg' 
                        : 'bg-slate-900/40 border-slate-800 hover:border-slate-700'
                    }`}
                  >
                    <div className="flex justify-between items-start mb-2">
                      <span className="text-[10px] font-bold text-blue-400 uppercase tracking-widest">{String(job.department)}</span>
                      {selectedJob?.id === job.id && <CheckCircle2 className="w-4 h-4 text-blue-500" />}
                    </div>
                    <h3 className="font-bold text-slate-100">{String(job.title)}</h3>
                    <p className="text-xs text-slate-500 mt-2 line-clamp-2">{String(job.description)}</p>
                  </button>
                ))}
              </div>
            </div>
          ) : (
            <div className="bg-slate-900/50 border border-slate-800 rounded-3xl p-6 h-[550px] flex flex-col shadow-xl">
              <div className="flex items-center gap-2 mb-6 text-slate-500 border-b border-slate-800/50 pb-4">
                <MessageSquare className="w-4 h-4" />
                <span className="text-[10px] font-bold uppercase tracking-widest">Live Transcript</span>
              </div>
              <div className="flex-1 overflow-y-auto space-y-4 pr-2 scrollbar-hide">
                {transcriptions.length === 0 ? (
                  <div className="h-full flex flex-col items-center justify-center opacity-20 text-center px-4">
                    <Loader2 className="w-8 h-8 animate-spin mb-4" />
                    <p className="text-[10px] font-bold uppercase tracking-widest">Listening...</p>
                  </div>
                ) : (
                  transcriptions.map((t, i) => (
                    <div key={i} className={`flex flex-col ${t.role === 'user' ? 'items-end' : 'items-start'}`}>
                      <span className="text-[9px] font-bold text-slate-600 uppercase mb-1">{t.role === 'user' ? 'You' : 'Alex (Recruiter)'}</span>
                      <div className={`max-w-[90%] px-4 py-2 rounded-2xl text-xs leading-relaxed ${
                        t.role === 'user' ? 'bg-blue-600 text-white shadow-lg shadow-blue-900/20' : 'bg-slate-800 text-slate-200 border border-slate-700'
                      }`}>
                        {String(t.text)}
                      </div>
                    </div>
                  ))
                )}
              </div>
            </div>
          )}
        </div>

        <div className="lg:col-span-8">
          <div className="bg-slate-900/30 border border-slate-800 rounded-[2.5rem] p-8 min-h-[550px] flex flex-col items-center justify-center relative overflow-hidden backdrop-blur-xl">
            {connectionError && (
              <div className="absolute top-8 left-1/2 -translate-x-1/2 w-[90%] bg-red-600/10 border border-red-500/50 p-4 rounded-2xl flex items-center gap-3 z-20 animate-in slide-in-from-top-4 duration-300">
                <WifiOff className="w-5 h-5 text-red-500" />
                <p className="text-xs font-bold text-red-500">{connectionError}</p>
                <button onClick={() => setConnectionError(null)} className="ml-auto text-red-500 hover:text-white transition-colors">
                  <XCircle className="w-4 h-4" />
                </button>
              </div>
            )}

            {!isConnected && !evaluation.verdict && !isConnecting && !isValidating && (
              <div className="text-center max-w-sm">
                <div className="w-20 h-20 bg-slate-800 rounded-3xl flex items-center justify-center mx-auto mb-8 border border-slate-700 shadow-xl">
                  <User className="w-8 h-8 text-slate-400" />
                </div>
                <h2 className="text-2xl font-bold mb-3 text-white">
                  {activeRoleName ? `Interviewing for ${activeRoleName}` : 'AI Voice Screening'}
                </h2>
                <p className="text-slate-400 text-sm mb-10">
                  {activeRoleName 
                    ? `Our recruiter Alex is ready to discuss the ${activeRoleName} position with you.` 
                    : 'Select or type a position to begin your automated screening call.'}
                </p>
                <button
                  disabled={!activeRoleName}
                  onClick={startCall}
                  className={`flex items-center gap-3 px-8 py-4 rounded-2xl font-bold transition-all ${
                    activeRoleName ? 'bg-blue-600 hover:bg-blue-500 text-white shadow-lg shadow-blue-900/20 active:scale-95' : 'bg-slate-800 text-slate-600 cursor-not-allowed'
                  }`}
                >
                  <Phone className="w-5 h-5" />
                  START INTERVIEW
                </button>
              </div>
            )}

            {isValidating && (
              <div className="text-center animate-pulse">
                <AlertCircle className="w-12 h-12 text-blue-500 mx-auto mb-6" />
                <p className="text-xs font-bold text-slate-500 uppercase tracking-[0.3em]">Validating Position...</p>
              </div>
            )}

            {isConnecting && (
              <div className="text-center">
                <Loader2 className="w-12 h-12 text-blue-500 animate-spin mx-auto mb-6" />
                <p className="text-xs font-bold text-slate-500 uppercase tracking-[0.3em]">Initializing Recruiter Bot...</p>
              </div>
            )}

            {isConnected && (
              <div className="text-center w-full max-w-lg">
                <h2 className="text-xl font-bold text-white mb-2 uppercase tracking-tight">{activeRoleName}</h2>
                <p className="text-[10px] font-bold text-blue-500 uppercase tracking-[0.2em] mb-12">Voice Active • Low Latency Mode</p>
                <div className="flex justify-center mb-10">
                   <canvas ref={visualizerCanvasRef} width={300} height={200} />
                </div>
                <button
                  onClick={endCall}
                  className="flex items-center gap-3 px-8 py-4 bg-red-600/10 border border-red-500/30 text-red-500 rounded-2xl font-bold hover:bg-red-600 hover:text-white transition-all shadow-xl shadow-red-900/10 mx-auto active:scale-95"
                >
                  <PhoneOff className="w-5 h-5" />
                  END CALL
                </button>
              </div>
            )}

            {evaluation.verdict && (
              <div className="w-full max-w-2xl animate-in fade-in slide-in-from-bottom-4 duration-700 scrollbar-hide overflow-y-auto max-h-[85vh] p-4">
                <div className="bg-slate-800/40 border border-slate-700 p-8 rounded-[2.5rem] space-y-8 shadow-2xl backdrop-blur-md">
                  <div className="flex justify-between items-center pb-6 border-b border-slate-700/50">
                    <div>
                      <h3 className="text-xs font-bold text-blue-400 uppercase tracking-widest mb-1">Feedback Report</h3>
                      <h2 className="text-2xl font-black text-white uppercase tracking-tighter">Evaluation Results</h2>
                    </div>
                    {evaluation.verdict === 'hired' ? (
                      <div className="flex flex-col items-center">
                        <CheckCircle2 className="w-10 h-10 text-green-500 mb-1" />
                        <span className="text-[10px] font-bold text-green-500 uppercase">Strong Fit</span>
                      </div>
                    ) : (
                      <div className="flex flex-col items-center">
                        <XCircle className="w-10 h-10 text-red-500 mb-1" />
                        <span className="text-[10px] font-bold text-red-500 uppercase">Keep Trying</span>
                      </div>
                    )}
                  </div>
                  
                  <div className="grid grid-cols-2 gap-4">
                    <div className="bg-slate-900/60 p-5 rounded-2xl border border-slate-800/50">
                      <div className="flex items-center gap-2 mb-2">
                        <BarChart3 className="w-4 h-4 text-blue-500" />
                        <span className="text-[10px] font-bold text-slate-500 uppercase tracking-wider">Score</span>
                      </div>
                      <div className="text-4xl font-black text-white leading-none">{String(evaluation.score)}<span className="text-sm text-slate-600 ml-1 font-bold">/ 10</span></div>
                    </div>
                    <div className="bg-slate-900/60 p-5 rounded-2xl border border-slate-800/50">
                      <div className="flex items-center gap-2 mb-2">
                        <Calendar className="w-4 h-4 text-blue-500" />
                        <span className="text-[10px] font-bold text-slate-500 uppercase tracking-wider">HR Pipeline</span>
                      </div>
                      <div className="text-xs font-bold text-slate-300 uppercase leading-none mt-2">{isInterviewBooked ? 'Interview Scheduled' : 'Review in Progress'}</div>
                    </div>
                  </div>

                  <div className="space-y-3">
                    <span className="text-[10px] font-bold text-slate-500 uppercase tracking-widest flex items-center gap-2">
                       <MessageSquare className="w-3 h-3" /> Summary
                    </span>
                    <p className="text-sm text-slate-300 leading-relaxed italic border-l-2 border-blue-500/50 pl-5 py-2 bg-blue-500/5 rounded-r-xl">
                      "{String(evaluation.summary)}"
                    </p>
                  </div>

                  <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
                    <div className="space-y-3">
                       <span className="text-[10px] font-bold text-green-500 uppercase tracking-widest flex items-center gap-2">
                          <ThumbsUp className="w-3 h-3" /> Key Strengths
                       </span>
                       <ul className="space-y-2">
                         {evaluation.pros.map((pro, idx) => (
                           <li key={idx} className="text-xs text-slate-300 bg-green-500/5 px-3 py-2 rounded-lg border border-green-500/10">
                             {pro}
                           </li>
                         ))}
                       </ul>
                    </div>
                    <div className="space-y-3">
                       <span className="text-[10px] font-bold text-orange-500 uppercase tracking-widest flex items-center gap-2">
                          <ThumbsDown className="w-3 h-3" /> Improvements
                       </span>
                       <ul className="space-y-2">
                         {evaluation.cons.map((con, idx) => (
                           <li key={idx} className="text-xs text-slate-300 bg-orange-500/5 px-3 py-2 rounded-lg border border-orange-500/10">
                             {con}
                           </li>
                         ))}
                       </ul>
                    </div>
                  </div>

                  {/* Email Section */}
                  <div className="pt-6 border-t border-slate-700/50 space-y-4">
                    {!isEmailSent ? (
                      <div className="space-y-4">
                        <div className="flex flex-col gap-2">
                          <label className="text-[10px] font-bold text-slate-500 uppercase tracking-widest">Get detailed feedback via email</label>
                          <div className="flex gap-2">
                            <div className="relative flex-1">
                              <Mail className="absolute left-3 top-1/2 -translate-y-1/2 w-4 h-4 text-slate-500" />
                              <input 
                                type="email" 
                                placeholder="you@example.com"
                                value={email}
                                onChange={(e) => setEmail(e.target.value)}
                                className="w-full bg-slate-900 border border-slate-700 rounded-xl py-3 pl-10 pr-4 text-sm focus:ring-2 focus:ring-blue-500 outline-none transition-all"
                              />
                            </div>
                            <button 
                              onClick={handleSendEmail}
                              disabled={isSendingEmail || !email}
                              className="px-6 bg-blue-600 hover:bg-blue-500 disabled:bg-slate-700 text-white rounded-xl font-bold flex items-center gap-2 transition-all active:scale-95"
                            >
                              {isSendingEmail ? <Loader2 className="w-4 h-4 animate-spin" /> : <Send className="w-4 h-4" />}
                              {isSendingEmail ? 'Sending...' : 'Send'}
                            </button>
                          </div>
                        </div>
                      </div>
                    ) : (
                      <div className="bg-green-500/10 border border-green-500/30 p-4 rounded-xl flex items-center gap-3 animate-in zoom-in-95 duration-300">
                        <div className="w-8 h-8 bg-green-500 rounded-full flex items-center justify-center">
                          <CheckCircle2 className="w-5 h-5 text-black" />
                        </div>
                        <div>
                          <p className="text-xs font-bold text-green-500 uppercase tracking-wide">Report Sent!</p>
                          <p className="text-[10px] text-slate-400">Check your inbox for a detailed performance breakdown.</p>
                        </div>
                      </div>
                    )}
                  </div>

                  <button
                    onClick={() => {
                      setEvaluation({ score: 0, summary: '', verdict: null, pros: [], cons: [] });
                      setSelectedJob(null);
                      setCustomJob('');
                    }}
                    className="w-full py-5 bg-white text-black font-black rounded-2xl text-xs uppercase tracking-[0.2em] hover:bg-slate-200 transition-all shadow-xl active:scale-95 flex items-center justify-center gap-2"
                  >
                    <Sparkles className="w-4 h-4" />
                    Interview for another role
                  </button>
                </div>
              </div>
            )}
          </div>
        </div>
      </main>

      <footer className="max-w-6xl mx-auto mt-12 pt-8 border-t border-slate-800/50 flex flex-col md:flex-row justify-between items-center gap-4 text-[10px] font-bold text-slate-600 uppercase tracking-widest">
        <p>TalentStream Recruitment Engine • v2.5</p>
        <div className="flex gap-6">
          <span className="hover:text-blue-500 transition-colors cursor-pointer">GDPR Compliance</span>
          <span className="hover:text-blue-500 transition-colors cursor-pointer">AI Ethical Framework</span>
          <span className="text-slate-700">© 2025</span>
        </div>
      </footer>
    </div>
  );
};

const container = document.getElementById('root');
if (container) {
  const root = createRoot(container);
  root.render(<TalentStreamAI />);
}
