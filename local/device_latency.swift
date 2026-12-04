// Prints the latency CoreAudio reports for the default input and output devices of this Mac.
// No microphone permission is needed: it reads device properties, it does not capture audio.
//   swiftc -O local/device_latency.swift -o /tmp/device_latency && /tmp/device_latency
import CoreAudio
import Foundation

func property<T>(_ device: AudioObjectID, _ selector: AudioObjectPropertySelector,
                 scope: AudioObjectPropertyScope, default value: T) -> T {
    var address = AudioObjectPropertyAddress(
        mSelector: selector, mScope: scope, mElement: kAudioObjectPropertyElementMain)
    var result = value
    var size = UInt32(MemoryLayout<T>.size)
    AudioObjectGetPropertyData(device, &address, 0, nil, &size, &result)
    return result
}

func name(_ device: AudioObjectID) -> String {
    var address = AudioObjectPropertyAddress(
        mSelector: kAudioObjectPropertyName, mScope: kAudioObjectPropertyScopeGlobal,
        mElement: kAudioObjectPropertyElementMain)
    var cfName: Unmanaged<CFString>?
    var size = UInt32(MemoryLayout<Unmanaged<CFString>?>.size)
    AudioObjectGetPropertyData(device, &address, 0, nil, &size, &cfName)
    return cfName?.takeRetainedValue() as String? ?? "?"
}

for (label, selector, scope) in [
    ("input ", kAudioHardwarePropertyDefaultInputDevice, kAudioObjectPropertyScopeInput),
    ("output", kAudioHardwarePropertyDefaultOutputDevice, kAudioObjectPropertyScopeOutput),
] {
    var address = AudioObjectPropertyAddress(
        mSelector: selector, mScope: kAudioObjectPropertyScopeGlobal,
        mElement: kAudioObjectPropertyElementMain)
    var device = AudioObjectID(0)
    var size = UInt32(MemoryLayout<AudioObjectID>.size)
    AudioObjectGetPropertyData(AudioObjectID(kAudioObjectSystemObject), &address, 0, nil, &size, &device)
    let rate: Float64 = property(device, kAudioDevicePropertyNominalSampleRate,
                                 scope: kAudioObjectPropertyScopeGlobal, default: 48000)
    let latency: UInt32 = property(device, kAudioDevicePropertyLatency, scope: scope, default: 0)
    let safety: UInt32 = property(device, kAudioDevicePropertySafetyOffset, scope: scope, default: 0)
    let buffer: UInt32 = property(device, kAudioDevicePropertyBufferFrameSize,
                                  scope: kAudioObjectPropertyScopeGlobal, default: 0)
    let frames = Double(latency + safety + buffer)
    print("\(label) \(name(device)): \(Int(rate)) Hz, latency \(latency) + safety \(safety) + buffer \(buffer) frames = \(String(format: "%.1f", frames / rate * 1000)) ms")
}
